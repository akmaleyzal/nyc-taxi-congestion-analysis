"""Shared pieces for the congestion-risk and demand-forecast notebooks.

Everything that depends on "normal" behaviour of a zone (its typical speed, demand, and the p25
congestion threshold) is computed from the training rows of a fold only, so the test month never
leaks into features or labels.
"""

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Walk-forward, expanding window: train on everything before the test month.
FOLDS = [
    ("2025-01", "2025-01-01", "2025-02-01"),
    ("2025-02", "2025-02-01", "2025-03-01"),
    ("2025-03", "2025-03-01", "2025-04-01"),
]
MIN_TRIP = 10  # zone-hours below this have an unstable median speed (checkpoint decision)
WEATHER = ["temp_c", "precip_mm", "precip_trace", "is_rain", "is_snow", "is_fog",
           "visibility_km", "wind_speed", "rel_humidity"]
CALENDAR = ["hour_of_day", "dow", "is_weekend", "is_holiday", "post_policy"]


def split(df: DataFrame, test_start: str, test_end: str, train_start: str | None = None):
    hour = F.col("hour")
    train = df.where(hour < F.lit(test_start).cast("timestamp"))
    if train_start:
        train = train.where(hour >= F.lit(train_start).cast("timestamp"))
    test = df.where((hour >= F.lit(test_start).cast("timestamp")) & (hour < F.lit(test_end).cast("timestamp")))
    return train, test


def zone_norms(train: DataFrame):
    """Per zone x hour-of-day x weekend: typical speed and demand. Per zone: p25 speed threshold."""
    ok = F.col("n_trip") >= MIN_TRIP
    by_slot = train.groupBy("zone", "hour_of_day", "is_weekend").agg(
        F.avg(F.when(ok, F.col("median_mph"))).alias("mph_norm"),
        F.avg("n_trip").alias("demand_norm"),
    )
    by_zone = train.where(ok).groupBy("zone").agg(
        F.percentile_approx("median_mph", 0.25, 1000).alias("p25_mph"))
    return by_slot, by_zone


def add_norm_features(df: DataFrame, by_slot: DataFrame, by_zone: DataFrame) -> DataFrame:
    """Lags expressed as deviation from the zone's normal; missing lags -> 1.0 (normal) + a flag."""
    out = df.join(F.broadcast(by_slot), ["zone", "hour_of_day", "is_weekend"], "left") \
            .join(F.broadcast(by_zone), "zone", "left")
    for lag in ("1h", "1d", "1w"):
        r = F.col(f"mph_lag{lag}") / F.col("mph_norm")
        out = out.withColumn(f"mph_dev_{lag}", F.coalesce(r, F.lit(1.0))) \
                 .withColumn(f"mph_dev_{lag}_missing", r.isNull().cast("double"))
        d = F.col(f"n_trip_lag{lag}") / F.when(F.col("demand_norm") > 0, F.col("demand_norm"))
        out = out.withColumn(f"demand_dev_{lag}", F.coalesce(d, F.lit(1.0)))
    return out


def classification_metrics(df: DataFrame, label: str = "label", pred: str = "pred", score: str | None = "score") -> dict:
    r = df.agg(
        F.sum(((F.col(pred) == 1) & (F.col(label) == 1)).cast("int")).alias("tp"),
        F.sum(((F.col(pred) == 1) & (F.col(label) == 0)).cast("int")).alias("fp"),
        F.sum(((F.col(pred) == 0) & (F.col(label) == 1)).cast("int")).alias("fn"),
        F.count("*").alias("n"),
        F.avg((F.col(pred) == F.col(label)).cast("double")).alias("accuracy"),
        F.avg(F.col(label).cast("double")).alias("actual_rate"),
        F.avg(F.col(pred).cast("double")).alias("pred_rate"),
    ).first()
    precision = r.tp / (r.tp + r.fp) if r.tp + r.fp else 0.0
    recall = r.tp / (r.tp + r.fn) if r.tp + r.fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if score:
        auc = BinaryClassificationEvaluator(rawPredictionCol=score, labelCol=label,
                                            metricName="areaUnderROC").evaluate(df)
    return {"n": r.n, "accuracy": r.accuracy, "precision": precision, "recall": recall, "f1": f1,
            "auc": auc, "%macet_aktual": 100 * r.actual_rate, "%macet_prediksi": 100 * r.pred_rate}


def regression_metrics(df: DataFrame, actual: str = "n_trip", pred: str = "pred") -> dict:
    r = df.agg(
        F.count("*").alias("n"),
        F.avg(F.abs(F.col(pred) - F.col(actual))).alias("mae"),
        F.sqrt(F.avg((F.col(pred) - F.col(actual)) ** 2)).alias("rmse"),
        (F.sum(F.abs(F.col(pred) - F.col(actual))) / F.sum(actual)).alias("wape"),
        (F.sum(pred) / F.sum(actual) - 1).alias("bias"),
    ).first()
    return {"n": r.n, "MAE": r.mae, "RMSE": r.rmse, "WAPE_%": 100 * r.wape, "bias_%": 100 * r.bias}
