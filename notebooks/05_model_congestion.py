import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import shutil

    import marimo as mo
    import numpy as np
    import pandas as pd
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.functions import array_to_vector, vector_to_array
    from pyspark.sql import functions as F
    from xgboost.spark import SparkXGBClassifier

    from nyc_taxi_congestion_analysis import modeling as M
    from nyc_taxi_congestion_analysis.spark import DATAMART, MODEL, PROCESSED, ROOT, get_spark
    from nyc_taxi_congestion_analysis.torch_dist import distributor

    spark = get_spark("05-congestion")
    mo.md(
        f"""
        # 05 · Model Risiko Kemacetan

        **Pertanyaan:** apakah sebuah zona pada **jam berikutnya** akan lebih lambat dari kuartil bawah kecepatan
        normalnya (median mph zona-jam < p25 zona itu)?

        - Unit: zona × jam dengan ≥ {M.MIN_TRIP} trip; data Q1 2024 + Q1 2025.
        - Validasi: walk-forward expanding bulanan (uji Jan, Feb, Mar 2025; latih semua data sebelumnya).
          Normal zona dan ambang p25 dihitung ulang dari data latih tiap lipatan.
        - Model: **XGBoost** (`SparkXGBClassifier`, training terdistribusi di worker Spark) vs **MLP PyTorch**
          (DistributedDataParallel diluncurkan oleh Spark `TorchDistributor`), dibandingkan dengan tiga baseline.
        """
    )
    return (DATAMART, F, M, MODEL, PROCESSED, ROOT, SparkXGBClassifier, VectorAssembler, array_to_vector, distributor,
            json, mo, np, pd, shutil, spark, vector_to_array)


@app.cell
def _(F, PROCESSED, spark):
    zh = (
        spark.read.parquet(str(PROCESSED / "zone_hour"))
        .where("period IN ('2024Q1', '2025Q1')")
        .withColumn("is_cbd", (F.col("region") == "CBD").cast("double"))
        .withColumn("is_airport", (F.col("region") == "Bandara").cast("double"))
        .withColumn("hour_sin", F.sin(2 * 3.141592653589793 * F.col("hour_of_day") / 24))
        .withColumn("hour_cos", F.cos(2 * 3.141592653589793 * F.col("hour_of_day") / 24))
    )
    return (zh,)


@app.cell
def _(M):
    FEATURES = (
        ["zone", "hour_of_day", "hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday", "post_policy",
         "is_cbd", "is_airport", "mph_norm", "p25_mph", "demand_norm"]
        + M.WEATHER
        + [f"mph_dev_{l}" for l in ("1h", "1d", "1w")]
        + [f"mph_dev_{l}_missing" for l in ("1h", "1d", "1w")]
        + [f"demand_dev_{l}" for l in ("1h", "1d", "1w")]
    )
    # MLP tidak memakai ID zona mentah (angka ID tidak bermakna jarak); info zona lewat mph_norm, p25, demand_norm.
    MLP_FEATURES = [c for c in FEATURES if c not in ("zone", "hour_of_day")]
    return FEATURES, MLP_FEATURES


@app.cell
def _(F, FEATURES, M):
    def build_fold(zh, test_start, test_end):
        train_raw, test_raw = M.split(zh, test_start, test_end)
        by_slot, by_zone = M.zone_norms(train_raw)

        def prep(df):
            out = (
                M.add_norm_features(df, by_slot, by_zone)
                .where((F.col("n_trip") >= M.MIN_TRIP) & F.col("p25_mph").isNotNull() & F.col("mph_norm").isNotNull())
                .withColumn("label", (F.col("median_mph") < F.col("p25_mph")).cast("double"))
            )
            for c in FEATURES:
                out = out.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(0.0)))
            return out

        train, test = prep(train_raw), prep(test_raw)
        pos = train.agg(F.avg("label")).first()[0]
        # Bobot kelas: kelas macet (minoritas) diberi bobot n_negatif / n_positif.
        train = train.withColumn("w", F.when(F.col("label") == 1, (1 - pos) / pos).otherwise(1.0))
        return train.cache(), test.cache(), pos

    return (build_fold,)


@app.cell
def _(F, M, VectorAssembler, array_to_vector, vector_to_array):
    def dense_features(df, cols):
        # VectorAssembler bisa menghasilkan sparse vector; XGBoost butuh dense agar 0 tidak dianggap missing.
        v = VectorAssembler(inputCols=cols, outputCol="_v").transform(df)
        return v.withColumn("features", array_to_vector(vector_to_array("_v"))).drop("_v")

    def baselines(test):
        rows = {"Baseline: kelas mayoritas": M.classification_metrics(test.withColumn("pred", F.lit(0.0)), score=None)}
        # Skor = p25 / kecepatan acuan: makin besar, makin mungkin di bawah ambang (bisa dibandingkan AUC-nya).
        for col, name in (("mph_norm", "Baseline: slot historis (zona × jam × tipe hari)"),
                          ("mph_lag1h", "Baseline: sama dengan 1 jam lalu"),
                          ("mph_lag1w", "Baseline: sama dengan pekan lalu")):
            b = (test.withColumn("pred", F.coalesce((F.col(col) < F.col("p25_mph")).cast("double"), F.lit(0.0)))
                 .withColumn("score", F.coalesce(F.col("p25_mph") / F.col(col), F.lit(0.0))))
            rows[name] = M.classification_metrics(b)
        return rows

    return baselines, dense_features


@app.cell
def _(F, FEATURES, SparkXGBClassifier, dense_features, vector_to_array):
    def fit_xgb(train, test):
        clf = SparkXGBClassifier(
            features_col="features", label_col="label", weight_col="w", num_workers=4,
            n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
            eval_metric="auc",
        )
        model = clf.fit(dense_features(train, FEATURES))
        pred = (
            model.transform(dense_features(test, FEATURES))
            .withColumn("score", vector_to_array("probability")[1])
            .withColumn("pred", (F.col("score") >= 0.5).cast("double"))
        )
        return model, pred

    return (fit_xgb,)


@app.cell
def _(F, MLP_FEATURES, ROOT, distributor, np, shutil, spark):
    def train_mlp(shard_dir, n_features, pos_weight, epochs, seed):
        # Berjalan di tiap proses DDP yang diluncurkan Spark TorchDistributor.
        import glob

        import numpy as np
        import pandas as pd
        import torch
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        dist.init_process_group("gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.manual_seed(seed)
        files = sorted(glob.glob(f"{shard_dir}/*.parquet"))[rank::world]  # tiap proses membaca shard berbeda
        df = pd.concat([pd.read_parquet(f) for f in files])
        x = torch.tensor(np.stack(df["x"].to_numpy()), dtype=torch.float32)
        y = torch.tensor(df["label"].to_numpy(), dtype=torch.float32).unsqueeze(1)
        net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        model = DDP(net)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        bs = 1024
        # Semua proses harus melakukan jumlah langkah yang sama (all-reduce DDP): ambil minimum antar shard.
        steps = torch.tensor([len(x) // bs])
        dist.all_reduce(steps, op=dist.ReduceOp.MIN)
        history = []
        for _ in range(epochs):
            perm = torch.randperm(len(x))
            total = 0.0
            for i in range(int(steps)):
                idx = perm[i * bs:(i + 1) * bs]
                opt.zero_grad()
                loss = loss_fn(model(x[idx]), y[idx])
                loss.backward()
                opt.step()
                total += loss.item()
            history.append(total / int(steps))
        state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        dist.destroy_process_group()
        return {"state": state, "history": history, "rank": rank, "rows": len(x)}

    def fit_mlp(train, test, pos, fold):
        import torch

        stats = train.agg(*[F.avg(c).alias(f"m_{c}") for c in MLP_FEATURES],
                          *[F.stddev(c).alias(f"s_{c}") for c in MLP_FEATURES]).first()
        mean = np.array([stats[f"m_{c}"] for c in MLP_FEATURES])
        std = np.array([stats[f"s_{c}"] or 1.0 for c in MLP_FEATURES])
        std[std == 0] = 1.0
        standardized = train.select(
            F.array(*[((F.col(c) - float(m)) / float(s)).cast("float")
                      for c, m, s in zip(MLP_FEATURES, mean, std)]).alias("x"), "label")

        shard_dir = ROOT / "tmp" / f"mlp_train_{fold}"
        shutil.rmtree(shard_dir, ignore_errors=True)
        # Spark menulis data latih terstandar ke 4 shard Parquet; 2 proses DDP masing-masing membaca 2 shard.
        standardized.repartition(4).write.parquet(str(shard_dir))
        out = distributor(num_processes=2).run(
            train_mlp, str(shard_dir).replace("\\", "/"), len(MLP_FEATURES), (1 - pos) / pos, 8, 42)

        net = torch.nn.Sequential(
            torch.nn.Linear(len(MLP_FEATURES), 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
        net.load_state_dict({k: torch.tensor(v) for k, v in out["state"].items()})
        net.eval()
        tp = test.select("zone", "hour", *MLP_FEATURES).toPandas()
        with torch.no_grad():
            xt = torch.tensor((tp[MLP_FEATURES].to_numpy() - mean) / std, dtype=torch.float32)
            tp["score"] = torch.sigmoid(net(xt)).squeeze(1).numpy().astype(float)
        scores = spark.createDataFrame(tp[["zone", "hour", "score"]])
        pred = test.join(scores, ["zone", "hour"]).withColumn("pred", (F.col("score") >= 0.5).cast("double"))
        return net, {"mean": mean.tolist(), "std": std.tolist(), "features": MLP_FEATURES}, out["history"], pred

    return (fit_mlp,)


@app.cell
def _(F, M, baselines, build_fold, fit_mlp, fit_xgb, pd, zh):
    # Walk-forward: tiap lipatan melatih ulang kedua model dengan data sampai sebelum bulan uji.
    results, predictions, mlp_history = [], [], {}
    final = {}
    for fold, test_start, test_end in M.FOLDS:
        train, test, pos = build_fold(zh, test_start, test_end)
        for _name, _m in baselines(test).items():
            results.append({"lipatan": fold, "model": _name, **_m})

        xgb_model, xgb_pred = fit_xgb(train, test)
        results.append({"lipatan": fold, "model": "XGBoost", **M.classification_metrics(xgb_pred)})

        mlp_net, mlp_scaler, hist, mlp_pred = fit_mlp(train, test, pos, fold)
        mlp_history[fold] = hist
        results.append({"lipatan": fold, "model": "MLP PyTorch (DDP)", **M.classification_metrics(mlp_pred)})

        _cols = ["zone", "hour", "region", "weather_cat", "label", "pred", "score"]
        for _name, _p in (("XGBoost", xgb_pred), ("MLP PyTorch (DDP)", mlp_pred)):
            predictions.append(_p.select(*_cols).withColumn("model", F.lit(_name)).withColumn("lipatan", F.lit(fold)))
        final = {"xgb": xgb_model, "mlp": mlp_net, "scaler": mlp_scaler, "train_rows": train.count()}

    metrics = pd.DataFrame(results)
    return final, metrics, mlp_history, predictions


@app.cell
def _(DATAMART, metrics, mo):
    _num = ["accuracy", "precision", "recall", "f1", "auc", "%macet_aktual", "%macet_prediksi"]
    metrics_mean = metrics.groupby("model", sort=False)[_num].mean().round(3).reset_index()
    DATAMART.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(DATAMART / "model_metrics_congestion.csv", index=False)
    mo.vstack([
        mo.md("## Hasil per lipatan (kelas positif = macet)"),
        mo.ui.table(metrics.round(3), selection=None, pagination=False),
        mo.md("## Rata-rata 3 lipatan"),
        mo.ui.table(metrics_mean, selection=None),
    ])
    return (metrics_mean,)


@app.cell
def _(F, PROCESSED, mo, predictions, spark):
    _all = predictions[0]
    for _p in predictions[1:]:
        _all = _all.unionByName(_p)
    PRED_PATH = PROCESSED / "pred_congestion"
    _all.write.mode("overwrite").parquet(str(PRED_PATH))
    _pred = spark.read.parquet(str(PRED_PATH))
    # Keterbatasan dalam angka: selisih %macet prediksi vs aktual per region dan kondisi cuaca.
    gap_by_group = (
        _pred.groupBy("model", "lipatan", "region", "weather_cat").agg(
            F.count("*").alias("zona_jam"),
            F.round(100 * F.avg("label"), 1).alias("%macet_aktual"),
            F.round(100 * F.avg("pred"), 1).alias("%macet_prediksi"),
            F.round(100 * F.sum(((F.col("pred") == 1) & (F.col("label") == 1)).cast("int"))
                    / F.sum("label"), 1).alias("recall_%"),
        ).withColumn("selisih_pp", F.round(F.col("%macet_prediksi") - F.col("%macet_aktual"), 1))
        .orderBy("model", "lipatan", "region", "weather_cat").toPandas()
    )
    gap_by_zone = (
        _pred.where("model = 'XGBoost' AND lipatan = '2025-03'").groupBy("zone").agg(
            F.count("*").alias("zona_jam"),
            F.round(100 * F.avg("label"), 1).alias("%macet_aktual"),
            F.round(100 * F.avg("pred"), 1).alias("%macet_prediksi"),
        ).withColumn("selisih_pp", F.round(F.col("%macet_prediksi") - F.col("%macet_aktual"), 1))
        .where("zona_jam >= 100").orderBy(F.desc(F.abs(F.col("selisih_pp")))).limit(15).toPandas()
    )
    mo.vstack([
        mo.md("## Keterbatasan: selisih prediksi vs aktual per region × cuaca"),
        mo.ui.table(gap_by_group, selection=None),
        mo.md("### 15 zona dengan selisih terbesar (XGBoost, uji Maret 2025)"),
        mo.ui.table(gap_by_zone, selection=None),
    ])
    return PRED_PATH, gap_by_group, gap_by_zone


@app.cell
def _(FEATURES, MODEL, final, json, mlp_history, mo, pd):
    import torch as _torch

    MODEL.mkdir(exist_ok=True)
    final["xgb"].write().overwrite().save(str(MODEL / "congestion_xgb"))
    _torch.save(final["mlp"].state_dict(), MODEL / "congestion_mlp.pt")
    (MODEL / "congestion_mlp_scaler.json").write_text(json.dumps(final["scaler"]), encoding="utf-8")

    _gain = final["xgb"].get_booster().get_score(importance_type="gain")
    importance = (
        pd.DataFrame([{"fitur": FEATURES[int(k[1:])], "gain": v} for k, v in _gain.items()])
        .sort_values("gain", ascending=False).reset_index(drop=True)
    )
    importance["% gain"] = (100 * importance.gain / importance.gain.sum()).round(1)
    mlp_loss = pd.DataFrame(mlp_history).round(4)
    mo.vstack([
        mo.md(f"## Model akhir (lipatan Maret, {final['train_rows']:,} baris latih) disimpan di `model/`"),
        mo.md("### Kepentingan fitur XGBoost (gain)"),
        mo.ui.table(importance, selection=None),
        mo.md("### Loss latih MLP per epoch (per lipatan)"),
        mo.ui.table(mlp_loss, selection=None),
    ])
    return importance, mlp_loss


if __name__ == "__main__":
    app.run()
