import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import OneHotEncoder, VectorAssembler
    from pyspark.ml.functions import array_to_vector, vector_to_array
    from pyspark.ml.regression import LinearRegression
    from pyspark.sql import functions as F
    from xgboost.spark import SparkXGBRegressor

    from nyc_taxi_congestion_analysis import modeling as M
    from nyc_taxi_congestion_analysis.spark import DATAMART, MODEL, PROCESSED, get_spark

    spark = get_spark("06-demand")
    mo.md(
        """
        # 06 · Model Prakiraan Permintaan

        **Pertanyaan:** berapa trip yang akan dijemput dari tiap zona pada **jam berikutnya**?

        - Unit: zona × jam pada deret bersambung **Okt 2024 → Mar 2025**; zona dengan rata-rata ≥ 5 trip/jam di Q4 2024.
          Jam tanpa trip tetap ikut (permintaan nol juga informasi).
        - Target dilatih sebagai `log1p(n_trip)`, dievaluasi pada skala trip.
        - Validasi: walk-forward expanding bulanan (uji Jan, Feb, Mar 2025).
        - Model: **XGBoost** (`SparkXGBRegressor`) vs **Linear Regression** (Spark MLlib, koefisien terbaca) vs tiga baseline.
        - Metrik: MAE (trip/jam), RMSE, WAPE = Σ|galat| / Σ aktual, bias = Σ prakiraan / Σ aktual − 1.
        """
    )
    return (DATAMART, F, LinearRegression, M, MODEL, OneHotEncoder, PROCESSED, Pipeline, SparkXGBRegressor, VectorAssembler,
            array_to_vector, mo, np, pd, spark, vector_to_array)


@app.cell
def _(F, PROCESSED, spark):
    _zh = spark.read.parquet(str(PROCESSED / "zone_hour")).where("series = '2024Q4-2025Q1'")
    # Zona aktif dipilih dari Q4 2024 saja (selalu bagian data latih di semua lipatan).
    active_zones = (
        _zh.where("period = '2024Q4'").groupBy("zone").agg(F.avg("n_trip").alias("avg_trip"))
        .where("avg_trip >= 5").select("zone")
    )
    zd = (
        _zh.join(F.broadcast(active_zones), "zone")
        .withColumn("is_cbd", (F.col("region") == "CBD").cast("double"))
        .withColumn("is_airport", (F.col("region") == "Bandara").cast("double"))
        .withColumn("hour_sin", F.sin(2 * 3.141592653589793 * F.col("hour_of_day") / 24))
        .withColumn("hour_cos", F.cos(2 * 3.141592653589793 * F.col("hour_of_day") / 24))
        .withColumn("y", F.log1p("n_trip"))
        .withColumn("log_lag1h", F.log1p("n_trip_lag1h"))
        .withColumn("log_lag1d", F.log1p("n_trip_lag1d"))
        .withColumn("log_lag1w", F.log1p("n_trip_lag1w"))
    )
    n_active_zones = active_zones.count()
    return n_active_zones, zd


@app.cell
def _(M):
    FEATURES = (
        ["zone", "hour_of_day", "hour_sin", "hour_cos", "dow", "is_weekend", "is_holiday", "post_policy",
         "is_cbd", "is_airport", "log_demand_norm", "log_lag1h", "log_lag1d", "log_lag1w",
         "demand_dev_1h", "demand_dev_1d", "demand_dev_1w"]
        + M.WEATHER
    )
    # Linear Regression: jam & hari sebagai one-hot (efeknya tidak linear), tanpa ID zona mentah.
    LR_NUMERIC = [c for c in FEATURES if c not in ("zone", "hour_of_day", "dow", "hour_sin", "hour_cos")]
    return FEATURES, LR_NUMERIC


@app.cell
def _(F, FEATURES, M):
    def build_fold(zd, test_start, test_end):
        train_raw, test_raw = M.split(zd, test_start, test_end)
        by_slot, by_zone = M.zone_norms(train_raw)

        def prep(df):
            out = M.add_norm_features(df, by_slot, by_zone).withColumn("log_demand_norm", F.log1p("demand_norm"))
            for c in FEATURES:
                out = out.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(0.0)))
            return out

        return prep(train_raw).cache(), prep(test_raw).cache()

    return (build_fold,)


@app.cell
def _(F, FEATURES, LR_NUMERIC, LinearRegression, OneHotEncoder, Pipeline, SparkXGBRegressor, VectorAssembler,
      array_to_vector, vector_to_array):
    def dense(df, cols):
        v = VectorAssembler(inputCols=cols, outputCol="_v").transform(df)
        return v.withColumn("features", array_to_vector(vector_to_array("_v"))).drop("_v")

    def to_trips(pred_df, col="prediction"):
        # Kembali ke skala trip; prakiraan negatif tidak masuk akal -> 0.
        return pred_df.withColumn("pred", F.greatest(F.expm1(F.col(col)), F.lit(0.0)))

    def fit_xgb(train, test):
        reg = SparkXGBRegressor(features_col="features", label_col="y", num_workers=4, n_estimators=500,
                                max_depth=7, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8)
        model = reg.fit(dense(train, FEATURES))
        return model, to_trips(model.transform(dense(test, FEATURES)))

    def fit_lr(train, test):
        pipe = Pipeline(stages=[
            OneHotEncoder(inputCols=["hour_of_day", "dow"], outputCols=["hour_oh", "dow_oh"], dropLast=True),
            VectorAssembler(inputCols=LR_NUMERIC + ["hour_oh", "dow_oh"], outputCol="features"),
            LinearRegression(featuresCol="features", labelCol="y", regParam=0.0, standardization=True),
        ])
        model = pipe.fit(train)
        return model, to_trips(model.transform(test))

    return fit_lr, fit_xgb


@app.cell
def _(F, M, build_fold, fit_lr, fit_xgb, pd, zd):
    results, predictions, final = [], [], {}
    for fold, test_start, test_end in M.FOLDS:
        train, test = build_fold(zd, test_start, test_end)
        _base = {
            "Baseline: sama dengan pekan lalu": test.withColumn("pred", F.coalesce("n_trip_lag1w", F.lit(0)).cast("double")),
            "Baseline: sama dengan 1 jam lalu": test.withColumn("pred", F.coalesce("n_trip_lag1h", F.lit(0)).cast("double")),
            "Baseline: rata-rata historis slot": test.withColumn("pred", F.col("demand_norm")),
        }
        for _name, _p in _base.items():
            results.append({"lipatan": fold, "model": _name, **M.regression_metrics(_p)})

        xgb_model, xgb_pred = fit_xgb(train, test)
        lr_model, lr_pred = fit_lr(train, test)
        for _name, _p in (("XGBoost", xgb_pred), ("Linear Regression", lr_pred)):
            results.append({"lipatan": fold, "model": _name, **M.regression_metrics(_p)})
            predictions.append(_p.select("zone", "hour", "region", "weather_cat", "n_trip", "pred")
                               .withColumn("model", F.lit(_name)).withColumn("lipatan", F.lit(fold)))
        final = {"xgb": xgb_model, "lr": lr_model, "train_rows": train.count()}

    metrics = pd.DataFrame(results)
    return final, metrics, predictions


@app.cell
def _(DATAMART, metrics, mo, n_active_zones):
    _num = ["MAE", "RMSE", "WAPE_%", "bias_%"]
    metrics_mean = metrics.groupby("model", sort=False)[_num].mean().round(2).reset_index()
    DATAMART.mkdir(parents=True, exist_ok=True)
    metrics.round(4).to_csv(DATAMART / "model_metrics_demand.csv", index=False)
    mo.vstack([
        mo.md(f"## Hasil per lipatan ({n_active_zones} zona aktif)"),
        mo.ui.table(metrics.round(2), selection=None, pagination=False),
        mo.md("## Rata-rata 3 lipatan"),
        mo.ui.table(metrics_mean, selection=None),
    ])
    return (metrics_mean,)


@app.cell
def _(F, PROCESSED, mo, predictions, spark):
    _all = predictions[0]
    for _p in predictions[1:]:
        _all = _all.unionByName(_p)
    PRED_PATH = PROCESSED / "pred_demand"
    _all.write.mode("overwrite").parquet(str(PRED_PATH))
    _pred = spark.read.parquet(str(PRED_PATH))
    # Keterbatasan dalam angka: galat per region dan kondisi cuaca.
    _err = F.abs(F.col("pred") - F.col("n_trip"))
    error_by_group = (
        _pred.groupBy("model", "region", "weather_cat").agg(
            F.count("*").alias("zona_jam"),
            F.round(F.avg("n_trip"), 1).alias("rata2_aktual"),
            F.round(F.avg(_err), 2).alias("MAE"),
            F.round(100 * F.sum(_err) / F.sum("n_trip"), 1).alias("WAPE_%"),
            F.round(100 * (F.sum("pred") / F.sum("n_trip") - 1), 1).alias("bias_%"),
        ).orderBy("model", "region", "weather_cat").toPandas()
    )
    error_by_zone = (
        _pred.where("model = 'XGBoost'").groupBy("zone").agg(
            F.round(F.avg("n_trip"), 1).alias("rata2_aktual"),
            F.round(F.avg(_err), 2).alias("MAE"),
            F.round(100 * F.sum(_err) / F.sum("n_trip"), 1).alias("WAPE_%"),
        ).orderBy(F.desc("MAE")).limit(15).toPandas()
    )
    mo.vstack([
        mo.md("## Keterbatasan: galat per region × cuaca (3 lipatan digabung)"),
        mo.ui.table(error_by_group, selection=None),
        mo.md("### 15 zona dengan MAE terbesar (XGBoost)"),
        mo.ui.table(error_by_zone, selection=None),
    ])
    return PRED_PATH, error_by_group, error_by_zone


@app.cell
def _(FEATURES, LR_NUMERIC, MODEL, final, mo, np, pd):
    MODEL.mkdir(exist_ok=True)
    final["xgb"].write().overwrite().save(str(MODEL / "demand_xgb"))
    final["lr"].write().overwrite().save(str(MODEL / "demand_lr"))

    _gain = final["xgb"].get_booster().get_score(importance_type="gain")
    importance = (
        pd.DataFrame([{"fitur": FEATURES[int(k[1:])], "gain": v} for k, v in _gain.items()])
        .sort_values("gain", ascending=False).reset_index(drop=True)
    )
    importance["% gain"] = (100 * importance.gain / importance.gain.sum()).round(1)

    # Koefisien Linear Regression pada skala log: exp(b) - 1 = perubahan % permintaan per satu unit fitur.
    _lr = final["lr"].stages[-1]
    _coef = np.array(_lr.coefficients.toArray())[: len(LR_NUMERIC)]
    lr_coefficients = pd.DataFrame({"fitur": LR_NUMERIC, "koefisien_log": _coef})
    lr_coefficients["Δ% permintaan per unit"] = (100 * (np.exp(lr_coefficients.koefisien_log) - 1)).round(2)
    lr_coefficients = lr_coefficients.sort_values("koefisien_log", key=abs, ascending=False).reset_index(drop=True)
    mo.vstack([
        mo.md(f"## Model akhir (lipatan Maret, {final['train_rows']:,} baris latih) disimpan di `model/`"),
        mo.md(f"Linear Regression R² latih: {_lr.summary.r2:.3f}"),
        mo.md("### Kepentingan fitur XGBoost (gain)"), mo.ui.table(importance, selection=None),
        mo.md("### Koefisien Linear Regression (fitur numerik)"), mo.ui.table(lr_coefficients, selection=None),
    ])
    return importance, lr_coefficients


if __name__ == "__main__":
    app.run()
