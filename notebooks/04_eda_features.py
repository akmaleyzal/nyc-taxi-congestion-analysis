import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from nyc_taxi_congestion_analysis.spark import PROCESSED, get_spark

    spark = get_spark("04-eda")
    # Checkpoint EDA memakai Q1 saja (2024 vs 2025, musim sama); Q4 2024 hanya untuk model prakiraan permintaan.
    zh = spark.read.parquet(str(PROCESSED / "zone_hour")).where("month <= 3")
    mo.md(
        """
        # 04 · EDA relevansi fitur (checkpoint sebelum model)

        Tujuan: memutuskan dengan bukti (1) ambang **macet** untuk model risiko kemacetan, (2) batas minimal trip per
        zona-jam, (3) fitur mana yang relevan untuk model risiko kemacetan dan model prakiraan permintaan, (4) perlu tidaknya
        Q1 2024 ikut data latih. Semua agregasi di Spark; hanya hasil kecil yang dibawa ke pandas.
        """
    )
    return F, PROCESSED, Window, mo, np, pd, plt, spark, zh


@app.cell
def _(F, mo, pd, zh):
    # 1. Cakupan: berapa zona-jam punya trip cukup agar median kecepatannya stabil?
    _rows = []
    for _n in (1, 5, 10, 20, 50):
        _r = zh.agg(
            F.avg((F.col("n_trip") >= _n).cast("int")),
            F.sum(F.when(F.col("n_trip") >= _n, F.col("n_trip"))) / F.sum("n_trip"),
        ).first()
        _rows.append({"min_trip": _n, "% zona-jam": round(100 * _r[0], 1), "% trip tercakup": round(100 * _r[1], 1)})
    coverage = pd.DataFrame(_rows)
    _zones = (
        zh.where("year = 2025").groupBy("zone", "region").agg(F.avg("n_trip").alias("rata2"))
        .groupBy("region").agg(
            F.count("*").alias("zona"),
            F.sum((F.col("rata2") >= 5).cast("int")).alias("zona dgn rata2 >= 5 trip/jam"),
        ).orderBy("region").toPandas()
    )
    mo.vstack([
        mo.md("## 1. Cakupan zona-jam"),
        mo.ui.table(coverage, selection=None),
        mo.ui.table(_zones, selection=None),
    ])
    return (coverage,)


@app.cell
def _(F, mo, zh):
    MIN_TRIP = 10  # kandidat; diputuskan di checkpoint
    # 2. Kandidat target B: 8 mph tetap vs persentil-25 per zona (dari Jan–Feb 2025 saja, tidak bocor ke Maret).
    _base = zh.where(f"year = 2025 AND n_trip >= {MIN_TRIP}")
    _p25 = _base.where("month <= 2").groupBy("zone").agg(
        F.percentile_approx("median_mph", 0.25, 1000).alias("p25_zone"))
    target_candidates = (
        _base.join(_p25, "zone")
        .groupBy("region").agg(
            F.count("*").alias("zona_jam"),
            F.round(F.percentile_approx("median_mph", 0.5, 1000), 1).alias("median_mph"),
            F.round(100 * F.avg((F.col("median_mph") < 8).cast("int")), 1).alias("% macet (<8 mph)"),
            F.round(100 * F.avg((F.col("median_mph") < F.col("p25_zone")).cast("int")), 1).alias("% macet (<p25 zona)"),
            F.round(100 * F.avg(F.when(F.col("month") == 3, (F.col("median_mph") < F.col("p25_zone")).cast("int"))), 1)
            .alias("% macet p25, Maret"),
        ).orderBy("region").toPandas()
    )
    mo.vstack([
        mo.md(f"## 2. Kandidat definisi macet (2025, zona-jam ≥ {MIN_TRIP} trip)"),
        mo.ui.table(target_candidates, selection=None),
    ])
    return MIN_TRIP, target_candidates


@app.cell
def _(F, MIN_TRIP, Window, zh):
    # Normalisasi: bandingkan tiap zona-jam dengan rata-rata zona yang sama, jam yang sama, tipe hari yang sama
    # (tahun yang sama). Tanpa ini efek cuaca tercampur efek jam (mis. salju malam = jalan memang sepi).
    _w = Window.partitionBy("year", "zone", "hour_of_day", "is_weekend")
    _ok = F.col("n_trip") >= MIN_TRIP
    zh_norm = (
        zh.withColumn("mph_ratio", F.when(_ok, F.col("median_mph") / F.avg(F.when(_ok, F.col("median_mph"))).over(_w)))
        .withColumn("demand_norm", F.avg("n_trip").over(_w))
        .withColumn("demand_ratio", F.when(F.col("demand_norm") > 0, F.col("n_trip") / F.col("demand_norm")))
    )
    _t = Window.partitionBy("year", "zone").orderBy("hour")
    for _c in ("mph_ratio", "demand_ratio"):
        zh_norm = zh_norm.withColumn(f"{_c}_lag1h", F.lag(_c, 1).over(_t)).withColumn(f"{_c}_lag1w", F.lag(_c, 168).over(_t))
    return (zh_norm,)


@app.cell
def _(F, mo, plt, zh_norm):
    # 3. Efek cuaca terhadap kecepatan (risiko kemacetan) dan permintaan (prakiraan permintaan), per region.
    def effect(df, key):
        return df.groupBy(*key).agg(
            F.count("*").alias("zona_jam"),
            F.round(100 * (F.avg("mph_ratio") - 1), 1).alias("Δ% kecepatan vs normal"),
            F.round(100 * (F.sum("n_trip") / F.sum("demand_norm") - 1), 1).alias("Δ% permintaan vs normal"),
        ).orderBy(*key).toPandas()

    weather_effect = effect(zh_norm, ["region", "weather_cat"])
    precip_effect = effect(
        zh_norm.withColumn("presip", F.when(F.col("precip_trace"), "1 trace")
                           .when(F.col("precip_mm") == 0, "0 nol")
                           .when(F.col("precip_mm") <= 1, "2 (0,1] mm")
                           .when(F.col("precip_mm") <= 3, "3 (1,3] mm")
                           .when(F.col("precip_mm") > 3, "4 >3 mm"))
        .where(F.col("presip").isNotNull()), ["presip"])
    temp_effect = effect(
        zh_norm.withColumn("suhu_bin_c", (F.floor(F.col("temp_c") / 5) * 5).cast("int"))
        .where(F.col("suhu_bin_c").isNotNull()), ["suhu_bin_c"])
    fog_effect = effect(zh_norm.where(F.col("is_fog").isNotNull()), ["is_fog"])
    # Stabilitas antar tahun: bila efek mirip di 2024 dan 2025, menggabungkan 2024 ke data latih lebih aman.
    weather_by_year = effect(zh_norm.withColumn("presip_berat", F.col("precip_mm") > 3), ["weather_cat", "presip_berat", "year"])

    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for _a, _col in zip(_ax, ["Δ% kecepatan vs normal", "Δ% permintaan vs normal"]):
        weather_effect.pivot(index="region", columns="weather_cat", values=_col).plot.bar(ax=_a, rot=0)
        _a.axhline(0, color="black", lw=0.8)
        _a.set_title(_col)
        _a.set_xlabel("")
    plt.tight_layout()
    mo.vstack([
        mo.md("## 3. Efek cuaca (dinormalisasi terhadap zona × jam × tipe hari yang sama)"),
        _fig,
        mo.ui.table(weather_effect, selection=None),
        mo.md("### Intensitas presipitasi"), mo.ui.table(precip_effect, selection=None),
        mo.md("### Suhu (bin 5 °C)"), mo.ui.table(temp_effect, selection=None),
        mo.md("### Kabut/kabut tipis (FG/BR)"), mo.ui.table(fog_effect, selection=None),
        mo.md("### Efek cuaca per tahun (stabilitas 2024 vs 2025)"), mo.ui.table(weather_by_year, selection=None),
    ])
    return fog_effect, precip_effect, temp_effect, weather_by_year, weather_effect


@app.cell
def _(F, MIN_TRIP, mo, np, plt, zh):
    # 4. Pola jam × hari (CBD, 2025): kandidat fitur kalender.
    _ok = F.col("n_trip") >= MIN_TRIP
    _hm = (
        zh.where("year = 2025 AND region = 'CBD'")
        .groupBy("dow", "hour_of_day").agg(
            (F.sum(F.when(_ok, F.col("median_mph") * F.col("n_trip"))) / F.sum(F.when(_ok, F.col("n_trip")))).alias("mph"),
            F.avg("n_trip").alias("trip"),
        ).toPandas()
    )
    _days = ["Min", "Sen", "Sel", "Rab", "Kam", "Jum", "Sab"]
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.4))
    for _a, _col, _t, _cm in zip(_ax, ["mph", "trip"],
                                 ["Median mph tertimbang (CBD)", "Rata-rata trip per zona-jam (CBD)"],
                                 ["RdYlGn", "Blues"]):
        _m = _hm.pivot(index="dow", columns="hour_of_day", values=_col).sort_index()
        _im = _a.imshow(_m.values, aspect="auto", cmap=_cm)
        _a.set_yticks(range(7), _days)
        _a.set_xticks(np.arange(0, 24, 3))
        _a.set_xlabel("jam")
        _a.set_title(_t)
        plt.colorbar(_im, ax=_a)
    plt.tight_layout()
    mo.vstack([mo.md("## 4. Pola jam × hari (CBD, Q1 2025)"), _fig])
    return


@app.cell
def _(F, MIN_TRIP, mo, pd, zh, zh_norm):
    # 5. Kekuatan fitur lag (nilai yang sudah diketahui sebelum jam itu).
    # Korelasi gabungan semua zona sebagian besar hanya mengukur "zona ramai tetap ramai"; yang relevan untuk
    # target macet (relatif terhadap normal zona) adalah korelasi pada *simpangan* dari normal zona×jam×tipe hari.
    _m = zh.where(f"year = 2025 AND n_trip >= {MIN_TRIP}")
    _d = (zh.where("year = 2025").withColumn("log_n", F.log1p("n_trip"))
          .withColumn("log_lag1h", F.log1p("n_trip_lag1h")).withColumn("log_lag1w", F.log1p("n_trip_lag1w")))
    _n = zh_norm.where("year = 2025")

    def corr(df, a, b):
        return df.where(F.col(a).isNotNull() & F.col(b).isNotNull()).stat.corr(a, b)

    lag_corr = pd.DataFrame([
        {"jenis": "level (gabungan zona)", "target": "median_mph", "fitur": "lag 1 jam", "korelasi": corr(_m, "median_mph", "mph_lag1h")},
        {"jenis": "level (gabungan zona)", "target": "median_mph", "fitur": "lag 1 minggu", "korelasi": corr(_m, "median_mph", "mph_lag1w")},
        {"jenis": "level (gabungan zona)", "target": "log1p(n_trip)", "fitur": "lag 1 jam", "korelasi": corr(_d, "log_n", "log_lag1h")},
        {"jenis": "level (gabungan zona)", "target": "log1p(n_trip)", "fitur": "lag 1 minggu", "korelasi": corr(_d, "log_n", "log_lag1w")},
        {"jenis": "simpangan dari normal", "target": "mph_ratio", "fitur": "lag 1 jam", "korelasi": corr(_n, "mph_ratio", "mph_ratio_lag1h")},
        {"jenis": "simpangan dari normal", "target": "mph_ratio", "fitur": "lag 1 minggu", "korelasi": corr(_n, "mph_ratio", "mph_ratio_lag1w")},
        {"jenis": "simpangan dari normal", "target": "demand_ratio", "fitur": "lag 1 jam", "korelasi": corr(_n, "demand_ratio", "demand_ratio_lag1h")},
        {"jenis": "simpangan dari normal", "target": "demand_ratio", "fitur": "lag 1 minggu", "korelasi": corr(_n, "demand_ratio", "demand_ratio_lag1w")},
    ]).round(3)
    mo.vstack([mo.md("## 5. Korelasi fitur lag (2025)"), mo.ui.table(lag_corr, selection=None)])
    return (lag_corr,)


@app.cell
def _(F, mo, zh_norm):
    # 6. Libur & akhir pekan.
    calendar_effect = (
        zh_norm.groupBy("year", "is_weekend", "is_holiday").agg(
            F.round(F.avg("n_trip"), 2).alias("rata2_trip_per_zona_jam"),
            F.round(F.avg("median_mph"), 2).alias("rata2_median_mph"),
            F.round(100 * (F.sum("n_trip") / F.sum("demand_norm") - 1), 1).alias("Δ% permintaan vs normal"),
        ).orderBy("year", "is_weekend", "is_holiday").toPandas()
    )
    mo.vstack([mo.md("## 6. Libur & akhir pekan"), mo.ui.table(calendar_effect, selection=None)])
    return (calendar_effect,)


@app.cell
def _(F, PROCESSED, mo, spark):
    # 7. Jumlah kejadian cuaca per bulan: cukupkah 2025 saja untuk belajar & menguji efek salju/hujan?
    weather_hours = (
        spark.read.parquet(str(PROCESSED / "weather_hourly"))
        .withColumn("tahun", F.year("hour")).withColumn("bulan", F.month("hour"))
        .groupBy("tahun", "bulan").agg(
            F.sum(F.col("is_rain").cast("int")).alias("jam_hujan"),
            F.sum(F.col("is_snow").cast("int")).alias("jam_salju"),
            F.sum((F.col("precip_mm") > 3).cast("int")).alias("jam_presip>3mm"),
        ).orderBy("tahun", "bulan").toPandas()
    )
    mo.vstack([
        mo.md("## 7. Stasiun-jam hujan/salju per bulan (3 stasiun)"),
        mo.ui.table(weather_hours, selection=None),
    ])
    return (weather_hours,)


@app.cell
def _(F, mo, plt, zh):
    # 8. Pratinjau P1: trip & kecepatan mingguan CBD vs non-CBD, 2024 vs 2025 (dasar DiD).
    _wk = (
        zh.where("region != 'Bandara'")
        .withColumn("minggu", F.weekofyear("hour"))
        .groupBy("year", "region", "minggu").agg(
            F.sum("n_trip").alias("trip"),
            (F.sum(F.col("median_mph") * F.col("n_trip"))
             / F.sum(F.when(F.col("median_mph").isNotNull(), F.col("n_trip")))).alias("mph"),
        ).where("minggu BETWEEN 2 AND 13").toPandas()
    )
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.4))
    for _a, _col in zip(_ax, ["trip", "mph"]):
        for (_y, _r), _g in _wk.groupby(["year", "region"]):
            _g = _g.sort_values("minggu")
            _a.plot(_g.minggu, _g[_col], marker="o", ms=3, ls="-" if _y == 2025 else "--", label=f"{_r} {_y}")
        _a.set_title({"trip": "Trip per minggu", "mph": "Median mph tertimbang"}[_col])
        _a.set_xlabel("minggu ke-")
        _a.legend(fontsize=8)
    _ax[0].set_ylim(bottom=0)
    plt.tight_layout()
    _s = _wk.groupby(["region", "year"]).agg(trip=("trip", "sum"), mph=("mph", "mean")).unstack("year")
    did_preview = _s.copy()
    did_preview[("Δ%", "trip")] = 100 * (_s[("trip", 2025)] / _s[("trip", 2024)] - 1)
    did_preview[("Δ%", "mph")] = 100 * (_s[("mph", 2025)] / _s[("mph", 2024)] - 1)
    did_preview.columns = [f"{a}_{b}" for a, b in did_preview.columns]
    did_preview = did_preview.round(2).reset_index()
    _i = did_preview.set_index("region")
    mo.vstack([
        mo.md("## 8. Pratinjau dampak kebijakan (minggu 2–13, CBD vs non-CBD, 2024 vs 2025)"),
        _fig,
        mo.ui.table(did_preview, selection=None),
        mo.md(f"DiD kasar: trip {(_i.loc['CBD', 'Δ%_trip'] - _i.loc['Non-CBD', 'Δ%_trip']):+.1f} pp, "
              f"kecepatan {(_i.loc['CBD', 'Δ%_mph'] - _i.loc['Non-CBD', 'Δ%_mph']):+.1f} pp "
              "(CBD relatif terhadap non-CBD)."),
    ])
    return (did_preview,)


@app.cell
def _(F, PROCESSED, mo, spark):
    # 8b. Kecepatan per trip menurut asal-tujuan: trip CBD->CBD seluruhnya di dalam zona tarif, jadi efek
    # kebijakan pada kecepatan paling murni terlihat di sana (trip dari CBD ke bandara sebagian besar di luar).
    _dz = spark.read.parquet(str(PROCESSED / "dim_zone")).select("LocationID", "region")
    _t = (
        spark.read.parquet(str(PROCESSED / "trips"))
        .withColumn("minggu", F.weekofyear("tpep_pickup_datetime"))
        .where("minggu BETWEEN 2 AND 13")
        .join(F.broadcast(_dz.withColumnRenamed("LocationID", "PULocationID").withColumnRenamed("region", "pu")), "PULocationID")
        .join(F.broadcast(_dz.withColumnRenamed("LocationID", "DOLocationID").withColumnRenamed("region", "do")), "DOLocationID")
        .withColumn("rute", F.when((F.col("pu") == "CBD") & (F.col("do") == "CBD"), "CBD->CBD")
                    .when((F.col("pu") == "Non-CBD") & (F.col("do") == "Non-CBD"), "Luar->Luar"))
        .where(F.col("rute").isNotNull())
    )
    route_speed = (
        _t.groupBy("rute", "year").agg(
            F.count("*").alias("trip"),
            F.percentile_approx("mph", 0.5, 2000).alias("median_mph"),
            F.percentile_approx("duration_min", 0.5, 2000).alias("median_menit"),
            F.percentile_approx("trip_distance", 0.5, 2000).alias("median_mil"),
        ).orderBy("rute", "year").toPandas()
    )
    _p = route_speed.pivot(index="rute", columns="year", values=["trip", "median_mph"])
    _chg = {r: (100 * (_p.loc[r, ("trip", 2025)] / _p.loc[r, ("trip", 2024)] - 1),
                100 * (_p.loc[r, ("median_mph", 2025)] / _p.loc[r, ("median_mph", 2024)] - 1)) for r in _p.index}
    mo.vstack([
        mo.md("## 8b. Kecepatan trip yang seluruhnya di dalam vs di luar CBD (minggu 2–13)"),
        mo.ui.table(route_speed, selection=None),
        mo.md(f"CBD->CBD: trip {_chg['CBD->CBD'][0]:+.1f}%, median mph {_chg['CBD->CBD'][1]:+.1f}%. "
              f"Luar->Luar: trip {_chg['Luar->Luar'][0]:+.1f}%, median mph {_chg['Luar->Luar'][1]:+.1f}%. "
              f"DiD kecepatan: {_chg['CBD->CBD'][1] - _chg['Luar->Luar'][1]:+.1f} pp."),
    ])
    return (route_speed,)


if __name__ == "__main__":
    app.run()
