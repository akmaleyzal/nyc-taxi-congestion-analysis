import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from nyc_taxi_congestion_analysis.spark import DATAMART, PROCESSED, get_spark

    spark = get_spark("07-datamart")
    DATAMART.mkdir(parents=True, exist_ok=True)
    mo.md(
        """
        # 07 · Data mart untuk Power BI

        Dirancang dari **pertanyaan → metrik → dimensi → chart**. Semua agregasi di Spark; tiap tabel disimpan
        sebagai satu file Parquet dan satu file CSV di `data/datamart/` supaya langsung bisa di-*Get Data* di Power BI.
        Relasi: `zone` → `dim_zone[LocationID]`, `date` → `dim_date[date]`. Waktu (`hour`) dalam jam lokal New York.
        """
    )
    return DATAMART, F, PROCESSED, Window, mo, pd, spark


@app.cell
def _(DATAMART):
    def save(pdf, name):
        pdf.to_parquet(DATAMART / f"{name}.parquet", index=False)
        pdf.to_csv(DATAMART / f"{name}.csv", index=False)
        return {"tabel": name, "baris": len(pdf), "kolom": len(pdf.columns)}

    return (save,)


@app.cell
def _(PROCESSED, save, spark):
    dim_zone = spark.read.parquet(str(PROCESSED / "dim_zone")).toPandas()
    summary_zone = save(dim_zone, "dim_zone")
    return dim_zone, summary_zone


@app.cell
def _(F, PROCESSED, save, spark):
    HOLIDAYS = ["2024-01-01", "2024-01-15", "2024-02-19",
                "2024-10-14", "2024-11-11", "2024-11-28", "2024-11-29", "2024-12-24", "2024-12-25", "2024-12-31",
                "2025-01-01", "2025-01-20", "2025-02-17"]
    _names = ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
    _days = F.create_map(*[x for i, d in enumerate(_names, 1) for x in (F.lit(i), F.lit(d))])
    dim_date = (
        spark.read.parquet(str(PROCESSED / "zone_hour")).select("date").distinct()
        .withColumn("year", F.year("date"))
        .withColumn("month", F.month("date"))
        .withColumn("period", F.concat_ws("Q", F.year("date"), F.quarter("date")))
        .withColumn("iso_week", F.weekofyear("date"))
        .withColumn("dow", F.dayofweek("date"))
        .withColumn("day_name", _days[F.dayofweek("date")])
        .withColumn("is_weekend", F.dayofweek("date").isin(1, 7))
        .withColumn("is_holiday", F.col("date").cast("string").isin(HOLIDAYS))
        .withColumn("policy_phase", F.when(F.col("date") >= F.lit("2025-01-05").cast("date"), "Pasca kebijakan")
                    .otherwise("Pra kebijakan"))
        .orderBy("date").toPandas()
    )
    summary_date = save(dim_date, "dim_date")
    return dim_date, summary_date


@app.cell
def _(F, PROCESSED, save, spark):
    # P1: dampak kebijakan. Harian per region pickup: volume, pendapatan, fee, kecepatan.
    _dz = spark.read.parquet(str(PROCESSED / "dim_zone")).select(F.col("LocationID").alias("PULocationID"), "region")
    _trips = spark.read.parquet(str(PROCESSED / "trips")).join(F.broadcast(_dz), "PULocationID")
    fact_policy_daily = (
        _trips.groupBy(F.to_date("tpep_pickup_datetime").alias("date"), "region").agg(
            F.count("*").alias("trips"),
            F.round(F.sum("total_amount"), 2).alias("revenue"),
            F.round(F.avg("total_amount"), 3).alias("revenue_per_trip"),
            F.round(F.sum(F.coalesce("cbd_congestion_fee", F.lit(0.0))), 2).alias("cbd_fee_total"),
            F.round(F.percentile_approx("mph", 0.5, 2000), 3).alias("median_mph"),
            F.round(F.percentile_approx("duration_min", 0.5, 2000), 3).alias("median_duration_min"),
        ).orderBy("date", "region").toPandas()
    )
    # Kecepatan trip yang seluruhnya di dalam vs di luar CBD (pembanding paling bersih untuk efek kebijakan).
    _do = _dz.select(F.col("PULocationID").alias("DOLocationID"), F.col("region").alias("do_region"))
    fact_policy_route_weekly = (
        _trips.join(F.broadcast(_do), "DOLocationID")
        .withColumn("route", F.when((F.col("region") == "CBD") & (F.col("do_region") == "CBD"), "CBD->CBD")
                    .when((F.col("region") == "Non-CBD") & (F.col("do_region") == "Non-CBD"), "Luar->Luar")
                    .when(F.col("region") == "CBD", "CBD->Luar").when(F.col("do_region") == "CBD", "Luar->CBD")
                    .otherwise("Bandara"))
        .groupBy(F.year("tpep_pickup_datetime").alias("year"),
                 F.concat_ws("Q", F.year("tpep_pickup_datetime"), F.quarter("tpep_pickup_datetime")).alias("period"),
                 F.weekofyear("tpep_pickup_datetime").alias("iso_week"), "route").agg(
            F.count("*").alias("trips"),
            F.round(F.percentile_approx("mph", 0.5, 2000), 3).alias("median_mph"),
            F.round(F.percentile_approx("duration_min", 0.5, 2000), 3).alias("median_duration_min"),
            F.round(F.avg("total_amount"), 3).alias("revenue_per_trip"),
        ).orderBy("period", "iso_week", "route").toPandas()
    )
    summary_policy = [save(fact_policy_daily, "fact_policy_daily"),
                      save(fact_policy_route_weekly, "fact_policy_route_weekly")]
    return fact_policy_daily, fact_policy_route_weekly, summary_policy


@app.cell
def _(F, PROCESSED, Window, save, spark):
    # P2: zona x jam dengan cuaca, plus rasio terhadap normal zona x jam x tipe hari (efek cuaca di Power BI).
    _zh = spark.read.parquet(str(PROCESSED / "zone_hour"))
    _w = Window.partitionBy("period", "zone", "hour_of_day", "is_weekend")
    _ok = F.col("n_trip") >= 10
    fact_zone_hour = (
        _zh.withColumn("mph_vs_normal",
                       F.when(_ok, F.col("median_mph") / F.avg(F.when(_ok, F.col("median_mph"))).over(_w)))
        .withColumn("demand_normal", F.avg("n_trip").over(_w))
        .where("n_trip > 0")
        .select("zone", "hour", "date", "period", "hour_of_day", "n_trip",
                F.round("median_mph", 3).alias("median_mph"),
                F.round("median_duration_min", 3).alias("median_duration_min"),
                F.round("revenue", 2).alias("revenue"), F.round("cbd_fee_total", 2).alias("cbd_fee_total"),
                "weather_cat", "precip_mm", "temp_c", "is_fog", "is_snow", "is_rain",
                F.round("mph_vs_normal", 4).alias("mph_vs_normal"), F.round("demand_normal", 3).alias("demand_normal"))
        .toPandas()
    )
    summary_zh = save(fact_zone_hour, "fact_zone_hour")
    return fact_zone_hour, summary_zh


@app.cell
def _(F, PROCESSED, save, spark):
    # P3: prediksi vs aktual di periode uji (walk-forward), untuk peta risiko dan audit galat.
    fact_congestion_pred = (
        spark.read.parquet(str(PROCESSED / "pred_congestion"))
        .withColumn("date", F.to_date("hour"))
        .select("zone", "hour", "date", "lipatan", "model", "weather_cat",
                F.col("label").cast("int").alias("macet_aktual"), F.col("pred").cast("int").alias("macet_prediksi"),
                F.round("score", 4).alias("prob_macet"))
        .toPandas()
    )
    fact_demand_pred = (
        spark.read.parquet(str(PROCESSED / "pred_demand"))
        .withColumn("date", F.to_date("hour"))
        .select("zone", "hour", "date", "lipatan", "model", "weather_cat",
                F.col("n_trip").alias("trip_aktual"), F.round("pred", 2).alias("trip_prakiraan"))
        .withColumn("galat_abs", F.round(F.abs(F.col("trip_prakiraan") - F.col("trip_aktual")), 2))
        .toPandas()
    )
    summary_pred = [save(fact_congestion_pred, "fact_congestion_pred"), save(fact_demand_pred, "fact_demand_pred")]
    return fact_congestion_pred, fact_demand_pred, summary_pred


@app.cell
def _(DATAMART, mo, pd, summary_date, summary_policy, summary_pred, summary_zh, summary_zone):
    datamart_summary = pd.DataFrame([summary_zone, summary_date, *summary_policy, summary_zh, *summary_pred])
    datamart_summary["MB_csv"] = [round((DATAMART / f"{t}.csv").stat().st_size / 1e6, 2)
                                  for t in datamart_summary.tabel]
    datamart_summary["MB_parquet"] = [round((DATAMART / f"{t}.parquet").stat().st_size / 1e6, 2)
                                      for t in datamart_summary.tabel]
    mo.vstack([
        mo.md("## Isi data mart"),
        mo.ui.table(datamart_summary, selection=None),
        mo.md("Tambahan dari notebook model: `model_metrics_congestion.csv`, `model_metrics_demand.csv`."),
    ])
    return (datamart_summary,)


if __name__ == "__main__":
    app.run()
