import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from pyspark.sql import functions as F

    from nyc_taxi_congestion_analysis.cleaning import add_trip_metrics, flag_drops
    from nyc_taxi_congestion_analysis.spark import PROCESSED, RAW, get_spark

    spark = get_spark("02-clean")
    mo.md(
        """
        # 02 · Pembersihan & mutu data (Spark)

        Semua pembersihan dan agregasi dijalankan di Spark. Keluaran: `data/processed/trips/`
        (Parquet, partisi `year`, `month` dari file sumber).
        """
    )
    return F, PROCESSED, RAW, add_trip_metrics, flag_drops, mo, plt, spark


@app.cell
def _(F, RAW, spark):
    # Kolom yang dipakai; kolom yang tidak ada di file tertentu diisi null (2024 tidak punya cbd_congestion_fee).
    COLS = {
        "VendorID": "int", "tpep_pickup_datetime": "timestamp", "tpep_dropoff_datetime": "timestamp",
        "passenger_count": "int", "trip_distance": "double", "RatecodeID": "int",
        "PULocationID": "int", "DOLocationID": "int", "payment_type": "int",
        "fare_amount": "double", "extra": "double", "mta_tax": "double", "tip_amount": "double",
        "tolls_amount": "double", "improvement_surcharge": "double", "total_amount": "double",
        "congestion_surcharge": "double", "airport_fee": "double", "cbd_congestion_fee": "double",
    }

    def read_month(path):
        df = spark.read.parquet(str(path))
        have = {c.lower(): c for c in df.columns}
        y, m = path.stem.split("_")[-1].split("-")
        sel = [
            (F.col(have[c.lower()]) if c.lower() in have else F.lit(None)).cast(t).alias(c)
            for c, t in COLS.items()
        ]
        period = f"{y}Q{(int(m) - 1) // 3 + 1}"
        return df.select(*sel, F.lit(int(y)).alias("src_year"), F.lit(int(m)).alias("src_month"),
                         F.lit(period).alias("period"))

    _paths = sorted((RAW / "taxi").glob("yellow_tripdata_*.parquet"))
    raw = read_month(_paths[0])
    for _p in _paths[1:]:
        raw = raw.unionByName(read_month(_p))
    return (raw,)


@app.cell
def _(F, add_trip_metrics, flag_drops, raw):
    # Baris tarif negatif = pembatalan/refund. Trip positif dengan kunci identik (vendor, waktu jemput & turun,
    # zona asal & tujuan) adalah transaksi yang dibatalkan itu -> ikut dibuang agar volume trip tidak menggelembung.
    TWIN_KEY = ["VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"]
    _f = flag_drops(add_trip_metrics(raw))
    _neg = _f.where(F.col("drop_reason") == "tarif_negatif").select(*TWIN_KEY).distinct().withColumn("_twin", F.lit(True))
    flagged = (
        _f.join(_neg, TWIN_KEY, "left")
        .withColumn("drop_reason", F.when(F.col("drop_reason").isNull() & F.col("_twin"), "kembaran_tarif_negatif")
                    .otherwise(F.col("drop_reason")))
        .drop("_twin")
    )
    return (flagged,)


@app.cell
def _(F, flagged, mo):
    # Satu pass Spark: jumlah baris per file dan per alasan buang.
    _counts = (
        flagged.groupBy("period", "src_month", F.coalesce("drop_reason", F.lit("(dipertahankan)")).alias("status"))
        .count().toPandas()
    )
    drop_by_month = _counts.pivot_table(index=["period", "src_month"], columns="status",
                                        values="count", fill_value=0)
    drop_by_month.insert(0, "mentah", drop_by_month.sum(axis=1))
    drop_by_month = drop_by_month.reset_index()

    _yr = _counts.groupby(["period", "status"])["count"].sum().unstack(0).fillna(0).astype(int)
    _yr.columns = _yr.columns.astype(str)
    _tot = _yr.sum()
    drop_summary = _yr.copy()
    for _c in _yr.columns:
        drop_summary[f"% {_c}"] = (100 * _yr[_c] / _tot[_c]).round(3)
    drop_summary = drop_summary.sort_values(_yr.columns[-1], ascending=False).reset_index()

    mo.vstack([
        mo.md(
            "## Baris dibuang per alasan\n\n"
            + "\n".join(f"- **{y}**: mentah {int(_tot[y]):,} → bersih "
                        f"{int(_yr.loc['(dipertahankan)', y]):,} "
                        f"(dibuang {int(_tot[y] - _yr.loc['(dipertahankan)', y]):,}, "
                        f"{100 * (1 - _yr.loc['(dipertahankan)', y] / _tot[y]):.2f}%)"
                        for y in _yr.columns)
            + "\n\nSatu baris hanya diberi alasan pertama yang cocok (urutan di `cleaning.rules()`), "
              "jadi jumlah per alasan tidak dobel."
        ),
        mo.ui.table(drop_summary, selection=None, pagination=False),
        mo.md("### Per file sumber"),
        mo.ui.table(drop_by_month, selection=None, pagination=False),
    ])
    return drop_by_month, drop_summary


@app.cell
def _(drop_summary, mo):
    _d = drop_summary.set_index("status")
    _r = {y: (_d.loc["kembaran_tarif_negatif", y], _d.loc["tarif_negatif", y]) for y in ("2024Q1", "2024Q4", "2025Q1")}
    mo.md(
        "## Masalah mutu: tarif negatif = transaksi batal\n\n"
        + "\n".join(f"- **{y}**: {neg:,} baris tarif negatif; {tw:,} trip positif kembarannya ikut dibuang "
                    f"({100 * tw / neg:.1f}% dari baris negatif)." for y, (tw, neg) in _r.items())
        + "\n\nBaris negatif melonjak dari 2024 ke 2025, tetapi porsi yang punya kembaran turun: format pencatatan "
          "pembatalan berubah antar tahun. Tanpa membuang kembaran, volume trip terhitung ganda (trip batal ikut dihitung)."
    )
    return


@app.cell
def _(F, PROCESSED, flagged):
    TRIPS = PROCESSED / "trips"
    (
        flagged.where(F.col("drop_reason").isNull())
        .drop("drop_reason")
        .withColumnRenamed("src_year", "year").withColumnRenamed("src_month", "month")
        .write.mode("overwrite").partitionBy("year", "month").parquet(str(TRIPS))
    )
    return (TRIPS,)


@app.cell
def _(TRIPS, spark):
    trips = spark.read.parquet(str(TRIPS))
    return (trips,)


@app.cell
def _(F, mo, plt, trips):
    # Distribusi kecepatan & durasi: bin log10 dihitung di Spark, hanya ~100 baris yang dibawa ke driver.
    def log_hist(col):
        return (
            trips.where(F.col(col) > 0)
            .groupBy((F.floor(F.log10(col) * 20) / 20).alias("bin")).count()
            .orderBy("bin").toPandas()
        )

    _stats = trips.select(
        F.mean("mph").alias("mean_mph"), F.skewness("mph").alias("skew_mph"),
        F.mean("duration_min").alias("mean_dur"), F.skewness("duration_min").alias("skew_dur"),
        F.percentile_approx("mph", [0.05, 0.25, 0.5, 0.75, 0.95], 10000).alias("q_mph"),
        F.percentile_approx("duration_min", [0.05, 0.25, 0.5, 0.75, 0.95], 10000).alias("q_dur"),
    ).first()

    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for _a, _c, _label in zip(_ax, ("mph", "duration_min"), ("Kecepatan (mph)", "Durasi (menit)")):
        _h = log_hist(_c)
        _a.bar(10 ** _h.bin, _h["count"], width=10 ** (_h.bin + 0.05) - 10 ** _h.bin, align="edge")
        _a.set_xscale("log")
        _a.set_xlabel(_label + ", skala log")
        _a.set_ylabel("jumlah trip")
    _ax[0].axvline(8, color="red", ls="--", lw=1)
    _ax[0].set_title("Distribusi kecepatan trip (garis: 8 mph)")
    _ax[1].set_title("Distribusi durasi trip")
    plt.tight_layout()

    mph_quantiles = dict(zip(["p5", "p25", "p50", "p75", "p95"], _stats.q_mph))
    mo.vstack([
        mo.md("## Bentuk distribusi"),
        _fig,
        mo.md(
            f"- Kecepatan: rata-rata {_stats.mean_mph:.1f} mph, median {_stats.q_mph[2]:.1f}, "
            f"p5–p95 {_stats.q_mph[0]:.1f}–{_stats.q_mph[4]:.1f}, skewness {_stats.skew_mph:.2f}.\n"
            f"- Durasi: rata-rata {_stats.mean_dur:.1f} menit, median {_stats.q_dur[2]:.1f}, "
            f"p5–p95 {_stats.q_dur[0]:.1f}–{_stats.q_dur[4]:.1f}, skewness {_stats.skew_dur:.2f}.\n"
            "- Keduanya menceng kanan (ekor panjang): median lebih representatif daripada rata-rata, "
            "sehingga agregasi zona×jam memakai **median**."
        ),
    ])
    return (mph_quantiles,)


@app.cell
def _(F, mo, trips):
    # Masalah mutu 1: cbd_congestion_fee sebelum/sesudah 5 Jan 2025.
    _t25 = trips.where("year = 2025")
    cbd_fee_quality = (
        _t25.withColumn("periode", F.when(F.to_date("tpep_pickup_datetime") < F.lit("2025-01-05").cast("date"),
                                          "pra (1-4 Jan)").otherwise("pasca (>= 5 Jan)"))
        .withColumn("nilai_fee", F.when(F.col("cbd_congestion_fee").isNull(), "null")
                    .when(F.col("cbd_congestion_fee") == 0, "0")
                    .when(F.col("cbd_congestion_fee") == 0.75, "0.75")
                    .otherwise("lainnya"))
        .groupBy("periode", "nilai_fee").count().orderBy("periode", "nilai_fee").toPandas()
    )
    fee_other_values = (
        _t25.where("cbd_congestion_fee NOT IN (0, 0.75)").groupBy("cbd_congestion_fee").count()
        .orderBy(F.desc("count")).limit(10).toPandas()
    )
    mo.vstack([
        mo.md("## Masalah mutu: `cbd_congestion_fee` (2025)"),
        mo.ui.table(cbd_fee_quality, selection=None),
        mo.md("Nilai fee selain 0 dan 0,75 (10 teratas):"),
        mo.ui.table(fee_other_values, selection=None),
    ])
    return cbd_fee_quality, fee_other_values


@app.cell
def _(F, mo, trips):
    # Masalah mutu 2: kolom yang sering kosong per tahun.
    _cols = ["passenger_count", "RatecodeID", "congestion_surcharge", "airport_fee", "payment_type"]
    null_share = (
        trips.withColumn("period", F.concat_ws("Q", "year", F.ceil(F.col("month") / 3).cast("int")))
        .groupBy("period").agg(
            F.count("*").alias("baris"),
            *[F.round(100 * F.avg(F.col(c).isNull().cast("int")), 2).alias(f"% null {c}") for c in _cols],
            F.round(100 * F.avg((F.col("payment_type") == 0).cast("int")), 2).alias("% payment_type=0"),
        ).orderBy("period").toPandas()
    )
    mo.vstack([
        mo.md("## Masalah mutu: kolom kosong per periode"),
        mo.ui.table(null_share, selection=None),
        mo.md(
            "Baris dengan `passenger_count`/`RatecodeID` kosong **tidak dibuang**: kolom itu tidak dipakai "
            "untuk kecepatan, durasi, atau zona; membuangnya justru mengurangi volume trip secara bias."
        ),
    ])
    return (null_share,)


if __name__ == "__main__":
    app.run()
