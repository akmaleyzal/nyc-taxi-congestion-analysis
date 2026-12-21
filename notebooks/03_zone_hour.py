import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import shapefile
    from pyproj import Transformer
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    from nyc_taxi_congestion_analysis.spark import PROCESSED, RAW, get_spark

    spark = get_spark("03-zone-hour")
    mo.md(
        """
        # 03 · Tabel zona×jam + join cuaca NOAA (Spark)

        Satu baris = satu **zona penjemputan × jam**. Kolom taksi (jumlah trip, median kecepatan, durasi,
        pendapatan) diagregasi dari trip bersih; kolom cuaca dari stasiun NOAA terdekat dengan centroid zona.
        Grid zona×jam dibuat lengkap (jam tanpa trip = `n_trip` 0) supaya lag dan model permintaan benar.
        """
    )
    return F, PROCESSED, RAW, Transformer, Window, mo, pd, shapefile, spark


@app.cell
def _(RAW, Transformer, pd, shapefile):
    # Centroid zona dari shapefile TLC (NY State Plane, feet) -> lat/lon WGS84.
    def polygon_centroid(points, parts):
        # Area-weighted centroid over all rings (holes have opposite winding, so they subtract).
        bounds = list(parts) + [len(points)]
        a_sum = cx = cy = 0.0
        for s, e in zip(bounds[:-1], bounds[1:]):
            ring = points[s:e]
            for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
                cross = x0 * y1 - x1 * y0
                a_sum += cross
                cx += (x0 + x1) * cross
                cy += (y0 + y1) * cross
        return cx / (3 * a_sum), cy / (3 * a_sum)

    _to_wgs = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)
    _rows = []
    with shapefile.Reader(str(RAW / "zones" / "shp" / "taxi_zones" / "taxi_zones.shp")) as _r:
        for _rec, _shp in zip(_r.records(), _r.shapes()):
            _x, _y = polygon_centroid(_shp.points, _shp.parts)
            _lon, _lat = _to_wgs.transform(_x, _y)
            _rows.append({"LocationID": int(_rec["LocationID"]), "lat": _lat, "lon": _lon})
    # Beberapa LocationID muncul >1 kali di shapefile -> rata-rata.
    centroids = pd.DataFrame(_rows).groupby("LocationID", as_index=False).mean()
    return (centroids,)


@app.cell
def _(RAW, centroids, pd):
    STATION_COORDS = {  # lat, lon stasiun NOAA
        "central_park": (40.7790, -73.9693),
        "laguardia": (40.7794, -73.8803),
        "jfk": (40.6386, -73.7622),
    }
    # Congestion Relief Zone = Manhattan di selatan (dan termasuk) 60th St. LocationID TLC yang seluruhnya
    # di dalam zona itu; Central Park, Lincoln Sq, Lenox Hill, UES/UWS dan pulau-pulau tidak termasuk.
    CBD_ZONES = {4, 12, 13, 45, 48, 50, 68, 79, 87, 88, 90, 100, 107, 113, 114, 125, 137, 144, 148, 158,
                 161, 162, 163, 164, 170, 186, 209, 211, 224, 229, 230, 231, 232, 233, 234, 246, 249, 261}
    AIRPORT_ZONES = {1, 132, 138}  # Newark, JFK, LaGuardia

    _lookup = pd.read_csv(RAW / "zones" / "taxi_zone_lookup.csv")
    dim_zone = _lookup.merge(centroids, on="LocationID", how="left")

    def nearest_station(row):
        if pd.isna(row.lat):
            return "central_park"
        return min(STATION_COORDS, key=lambda s: (STATION_COORDS[s][0] - row.lat) ** 2
                   + ((STATION_COORDS[s][1] - row.lon) * 0.76) ** 2)  # cos(40.7°) untuk skala bujur

    dim_zone["station"] = dim_zone.apply(nearest_station, axis=1)
    dim_zone["region"] = dim_zone.LocationID.map(
        lambda z: "CBD" if z in CBD_ZONES else "Bandara" if z in AIRPORT_ZONES else "Non-CBD")
    dim_zone.groupby(["region", "station"]).size().rename("jumlah_zona").reset_index()
    return CBD_ZONES, dim_zone


@app.cell
def _(F, RAW, Window, spark):
    # Cuaca NOAA LCD: ambil laporan rutin FM-15 (jam :51). DATE ditulis dalam Local Standard Time (UTC-5,
    # tanpa DST), jadi diberi offset -05:00 lalu dibaca dalam zona waktu sesi (America/New_York).
    # Observasi jam hh:51 dipakai untuk jam hh+1 -> cuaca yang sudah diketahui saat jam dimulai.
    def _num(c):
        # Nilai berbendera ("1.2s" = suspect) diambil angkanya; kosong -> null (ANSI mode: try_cast).
        return F.regexp_extract(F.col(c), r"(-?\d+(\.\d+)?)", 1).try_cast("double")

    _lcd = (
        spark.read.option("header", True).csv(str(RAW / "weather" / "lcd_*.csv"))
        .withColumn("station", F.regexp_extract(F.input_file_name(), r"lcd_([a-z_]+)_\d{4}q\d", 1))
        .where(F.trim("REPORT_TYPE") == "FM-15")
        .withColumn("ts", F.to_timestamp(F.concat("DATE", F.lit("-05:00")), "yyyy-MM-dd'T'HH:mm:ssXXX"))
        .withColumn("hour", F.date_trunc("hour", F.col("ts") + F.expr("INTERVAL 9 MINUTES")))
        .select(
            "station", "hour",
            _num("HourlyDryBulbTemperature").alias("temp_c"),
            F.when(F.trim("HourlyPrecipitation") == "T", 0.0).otherwise(_num("HourlyPrecipitation")).alias("precip_mm"),
            (F.trim("HourlyPrecipitation") == "T").alias("precip_trace"),
            _num("HourlyVisibility").alias("visibility_km"),
            _num("HourlyWindSpeed").alias("wind_speed"),
            _num("HourlyRelativeHumidity").alias("rel_humidity"),
            F.coalesce(F.col("HourlyPresentWeatherType"), F.lit("")).alias("wx"),
        )
        .dropDuplicates(["station", "hour"])
    )
    # Grid jam lengkap per stasiun: Q1 2024, lalu deret bersambung Okt 2024 - Mar 2025.
    # Jam kosong diisi observasi terakhir maks 3 jam sebelumnya.
    _ranges = [("2024-01-01 00:00:00", "2024-03-31 23:00:00"), ("2024-10-01 00:00:00", "2025-03-31 23:00:00")]
    _grid = (
        spark.createDataFrame(_ranges, ["start", "end"])
        .select(F.explode(F.sequence(F.to_timestamp("start"), F.to_timestamp("end"),
                                     F.expr("INTERVAL 1 HOUR"))).alias("hour"))
        .crossJoin(_lcd.select("station").distinct())
    )
    _w = Window.partitionBy("station").orderBy("hour").rowsBetween(-3, 0)
    _cols = ["temp_c", "precip_mm", "precip_trace", "visibility_km", "wind_speed", "rel_humidity", "wx"]
    _filled = (
        _grid.join(_lcd, ["station", "hour"], "left")
        .select("station", "hour", *[F.last(c, ignorenulls=True).over(_w).alias(c) for c in _cols])
    )
    # Celah panjang (mis. Central Park 2025 kosong ~100 jam) diisi dari stasiun terdekat lain.
    _backup = {"central_park": "laguardia", "laguardia": "central_park", "jfk": "laguardia"}
    _fb = (
        _filled.withColumnRenamed("station", "backup_station")
        .select("backup_station", "hour", *[F.col(c).alias(f"fb_{c}") for c in _cols])
    )
    _map = spark.createDataFrame(list(_backup.items()), ["station", "backup_station"])
    weather_hourly = (
        _filled.join(F.broadcast(_map), "station")
        .join(_fb, ["backup_station", "hour"], "left")
        .withColumn("weather_from_backup", F.col("temp_c").isNull() & F.col("fb_temp_c").isNotNull())
        .select("station", "hour", "weather_from_backup",
                *[F.when(F.col("temp_c").isNull(), F.col(f"fb_{c}")).otherwise(F.col(c)).alias(c) for c in _cols])
        .withColumn("is_snow", F.col("wx").rlike(r"SN|PL|GS"))  # FZRA/FZFG -> hujan/kabut
        .withColumn("is_rain", F.col("wx").rlike(r"RA|DZ") | (F.col("precip_mm") > 0))
        .withColumn("is_fog", F.col("wx").rlike(r"FG|BR"))
        .withColumn("weather_cat", F.when(F.col("is_snow"), "Salju").when(F.col("is_rain"), "Hujan").otherwise("Kering"))
    )
    return (weather_hourly,)


@app.cell
def _(F, PROCESSED, mo, spark, weather_hourly):
    WEATHER = PROCESSED / "weather_hourly"
    weather_hourly.write.mode("overwrite").parquet(str(WEATHER))
    weather_summary = (
        spark.read.parquet(str(WEATHER)).groupBy(F.concat_ws("Q", F.year("hour"), F.quarter("hour")).alias("periode"), "station").agg(
            F.count("*").alias("jam"),
            F.sum(F.col("weather_from_backup").cast("int")).alias("jam_diisi_stasiun_lain"),
            F.sum(F.col("temp_c").isNull().cast("int")).alias("jam_tanpa_data"),
            F.sum(F.col("is_rain").cast("int")).alias("jam_hujan"),
            F.sum(F.col("is_snow").cast("int")).alias("jam_salju"),
            F.round(F.sum("precip_mm"), 1).alias("total_presip_mm"),
            F.round(F.avg("temp_c"), 1).alias("suhu_rata2"),
        ).orderBy("periode", "station").toPandas()
    )
    mo.vstack([mo.md("## Ringkasan cuaca per stasiun"), mo.ui.table(weather_summary, selection=None)])
    return WEATHER, weather_summary


@app.cell
def _(F, PROCESSED, spark):
    trips = spark.read.parquet(str(PROCESSED / "trips")).withColumn(
        "hour", F.date_trunc("hour", "tpep_pickup_datetime"))
    return (trips,)


@app.cell
def _(CBD_ZONES, F, mo, trips):
    # Sanity check daftar CBD: pickup di CBD (2025, >= 5 Jan) seharusnya hampir selalu kena fee.
    _share = (
        trips.where("year = 2025 AND tpep_pickup_datetime >= '2025-01-05'")
        .groupBy("PULocationID").agg(
            F.count("*").alias("trip"),
            F.round(F.avg((F.col("cbd_congestion_fee") > 0).cast("int")), 3).alias("porsi_kena_fee"))
        .where("trip >= 500").toPandas()
    )
    _share["di_daftar_cbd"] = _share.PULocationID.isin(CBD_ZONES)
    cbd_check = _share.sort_values("porsi_kena_fee", ascending=False)
    _odd = cbd_check[(cbd_check.di_daftar_cbd & (cbd_check.porsi_kena_fee < 0.9))
                     | (~cbd_check.di_daftar_cbd & (cbd_check.porsi_kena_fee >= 0.9))]
    mo.vstack([
        mo.md(
            f"## Cek daftar CBD terhadap `cbd_congestion_fee`\n\n"
            f"Zona CBD (daftar): median porsi trip kena fee "
            f"{cbd_check[cbd_check.di_daftar_cbd].porsi_kena_fee.median():.3f}; non-CBD "
            f"{cbd_check[~cbd_check.di_daftar_cbd].porsi_kena_fee.median():.3f}. "
            f"Zona yang tidak konsisten (CBD < 0,9 atau non-CBD ≥ 0,9): **{len(_odd)}**."
        ),
        mo.ui.table(_odd, selection=None),
    ])
    return (cbd_check,)


@app.cell
def _(F, trips):
    _cbd_fee = F.coalesce(F.col("cbd_congestion_fee"), F.lit(0.0))
    zone_agg = trips.groupBy(F.col("PULocationID").alias("zone"), "hour").agg(
        F.count("*").alias("n_trip"),
        F.percentile_approx("mph", 0.5, 1000).alias("median_mph"),
        F.percentile_approx("duration_min", 0.5, 1000).alias("median_duration_min"),
        F.percentile_approx("trip_distance", 0.5, 1000).alias("median_distance_mi"),
        F.sum("total_amount").alias("revenue"),
        F.sum(_cbd_fee).alias("cbd_fee_total"),
    )
    return (zone_agg,)


@app.cell
def _(F, PROCESSED, WEATHER, Window, dim_zone, spark, zone_agg):
    _zones = spark.createDataFrame(dim_zone[["LocationID", "region", "station"]]).withColumnRenamed("LocationID", "zone")
    _weather = spark.read.parquet(str(WEATHER))
    # Grid lengkap: setiap zona yang pernah punya trip × setiap jam Q1 2024 dan Q1 2025.
    _grid = (
        zone_agg.select("zone").distinct()
        .crossJoin(_weather.select("hour").distinct())
        .join(F.broadcast(_zones), "zone")
    )

    # Libur federal + hari dengan pola perjalanan libur (Jumat setelah Thanksgiving, 24 & 31 Des).
    HOLIDAYS = ["2024-01-01", "2024-01-15", "2024-02-19",
                "2024-10-14", "2024-11-11", "2024-11-28", "2024-11-29", "2024-12-24", "2024-12-25", "2024-12-31",
                "2025-01-01", "2025-01-20", "2025-02-17"]
    # Lag dihitung per deret bersambung: Q1 2024 sendiri, Okt 2024 - Mar 2025 satu deret.
    _series = F.when(F.col("hour") < F.lit("2024-04-01").cast("timestamp"), "2024Q1").otherwise("2024Q4-2025Q1")
    _w = Window.partitionBy("zone", "series").orderBy("hour")
    zone_hour = (
        _grid.join(zone_agg, ["zone", "hour"], "left")
        .fillna({"n_trip": 0, "revenue": 0.0, "cbd_fee_total": 0.0})
        .join(F.broadcast(_weather), ["station", "hour"], "left")
        .withColumn("series", _series)
        .withColumn("year", F.year("hour"))
        .withColumn("month", F.month("hour"))
        .withColumn("period", F.concat_ws("Q", F.year("hour"), F.quarter("hour")))
        .withColumn("date", F.to_date("hour"))
        .withColumn("hour_of_day", F.hour("hour"))
        .withColumn("dow", F.dayofweek("hour"))  # 1 = Minggu
        .withColumn("is_weekend", F.col("dow").isin(1, 7))
        .withColumn("is_holiday", F.col("date").cast("string").isin(HOLIDAYS))
        .withColumn("post_policy", F.col("hour") >= F.lit("2025-01-05 00:00:00").cast("timestamp"))
        .withColumn("n_trip_lag1h", F.lag("n_trip", 1).over(_w))
        .withColumn("n_trip_lag1w", F.lag("n_trip", 168).over(_w))
        .withColumn("mph_lag1h", F.lag("median_mph", 1).over(_w))
        .withColumn("mph_lag1w", F.lag("median_mph", 168).over(_w))
        .withColumn("n_trip_lag1d", F.lag("n_trip", 24).over(_w))
        .withColumn("mph_lag1d", F.lag("median_mph", 24).over(_w))
    )
    ZONE_HOUR = PROCESSED / "zone_hour"
    zone_hour.write.mode("overwrite").partitionBy("year").parquet(str(ZONE_HOUR))
    spark.createDataFrame(dim_zone).write.mode("overwrite").parquet(str(PROCESSED / "dim_zone"))
    return (ZONE_HOUR,)


@app.cell
def _(F, ZONE_HOUR, mo, spark):
    zone_hour_summary = spark.read.parquet(str(ZONE_HOUR)).groupBy("period").agg(
        F.count("*").alias("baris_zona_jam"),
        F.countDistinct("zone").alias("zona"),
        F.sum("n_trip").alias("total_trip"),
        F.round(100 * F.avg(F.col("temp_c").isNull().cast("int")), 3).alias("% cuaca null"),
        F.round(100 * F.avg((F.col("n_trip") == 0).cast("int")), 1).alias("% jam tanpa trip"),
    ).orderBy("period").toPandas()
    mo.vstack([mo.md("## Ringkasan `zone_hour`"), mo.ui.table(zone_hour_summary, selection=None)])
    return (zone_hour_summary,)


if __name__ == "__main__":
    app.run()
