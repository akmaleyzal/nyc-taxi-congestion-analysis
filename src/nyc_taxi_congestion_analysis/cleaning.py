from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

UNKNOWN_ZONES = [264, 265]


def add_trip_metrics(df: DataFrame) -> DataFrame:
    dur = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60.0
    return df.withColumn("duration_min", dur).withColumn(
        "mph", F.when(dur > 0, F.col("trip_distance") / (dur / 60.0))
    )


def rules() -> list[tuple[str, Column]]:
    c = F.col
    return [
        ("null_kolom_inti", c("tpep_pickup_datetime").isNull() | c("tpep_dropoff_datetime").isNull()
         | c("trip_distance").isNull() | c("PULocationID").isNull() | c("DOLocationID").isNull()),
        ("pickup_di_luar_bulan_file", (F.year("tpep_pickup_datetime") != c("src_year"))
         | (F.month("tpep_pickup_datetime") != c("src_month"))),
        ("durasi_nol_atau_negatif", c("duration_min") <= 0),
        ("durasi_lebih_3_jam", c("duration_min") > 180),
        ("jarak_nol_atau_negatif", c("trip_distance") <= 0),
        ("jarak_lebih_100_mil", c("trip_distance") > 100),
        ("kecepatan_lebih_80_mph", c("mph") > 80),
        ("tarif_negatif", (c("fare_amount") < 0) | (c("total_amount") < 0)),
        ("zona_tidak_dikenal", c("PULocationID").isin(UNKNOWN_ZONES) | c("DOLocationID").isin(UNKNOWN_ZONES)),
    ]


def flag_drops(df: DataFrame) -> DataFrame:
    reason = F.coalesce(*[F.when(cond, F.lit(name)) for name, cond in rules()])
    return df.withColumn("drop_reason", reason)
