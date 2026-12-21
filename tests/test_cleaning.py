from datetime import datetime as dt

from nyc_taxi_congestion_analysis.cleaning import add_trip_metrics, flag_drops
from nyc_taxi_congestion_analysis.spark import get_spark


def test_flag_drops_picks_first_matching_reason():
    spark = get_spark("test", memory="1g")
    t0 = dt(2025, 1, 10, 8, 0)
    rows = [
        # pickup, dropoff, distance, PU, DO, fare, total, expected
        (t0, dt(2025, 1, 10, 8, 20), 3.0, 161, 236, 15.0, 20.0, None),
        (t0, t0, 1.0, 161, 236, 5.0, 8.0, "durasi_nol_atau_negatif"),
        (dt(2024, 12, 31, 23, 50), dt(2025, 1, 1, 0, 5), 2.0, 161, 236, 9.0, 12.0, "pickup_di_luar_bulan_file"),
        (t0, dt(2025, 1, 10, 8, 10), 0.0, 161, 236, 5.0, 8.0, "jarak_nol_atau_negatif"),
        (t0, dt(2025, 1, 10, 8, 1), 5.0, 161, 236, 20.0, 25.0, "kecepatan_lebih_80_mph"),
        (t0, dt(2025, 1, 10, 8, 20), 3.0, 264, 236, 15.0, 20.0, "zona_tidak_dikenal"),
        (t0, dt(2025, 1, 10, 8, 20), 3.0, 161, 236, -15.0, -20.0, "tarif_negatif"),
    ]
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance",
            "PULocationID", "DOLocationID", "fare_amount", "total_amount", "expected"]
    df = spark.createDataFrame(rows, cols).selectExpr("*", "2025 AS src_year", "1 AS src_month")
    out = flag_drops(add_trip_metrics(df)).select("expected", "drop_reason").collect()
    assert [r.drop_reason for r in out] == [r.expected for r in out]
