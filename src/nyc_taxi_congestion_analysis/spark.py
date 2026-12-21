"""Shared Spark session and project paths."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DATAMART = ROOT / "data" / "datamart"
MODEL = ROOT / "model"


def get_spark(app: str = "nyc-taxi", memory: str = "8g"):
    # Spark's Python workers would otherwise pick the WindowsApps `python3` stub.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if sys.platform == "win32" and not os.environ.get("JAVA_HOME"):
        # Shells started before the JDK install don't see JAVA_HOME; read the persisted value.
        import winreg

        for hive, key in ((winreg.HKEY_CURRENT_USER, r"Environment"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    os.environ["JAVA_HOME"] = winreg.QueryValueEx(k, "JAVA_HOME")[0]
                    break
            except OSError:
                pass
    hadoop = ROOT / "tools" / "hadoop"
    if (hadoop / "bin" / "winutils.exe").exists():
        os.environ.setdefault("HADOOP_HOME", str(hadoop))
        os.environ["PATH"] = str(hadoop / "bin") + os.pathsep + os.environ["PATH"]

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.ui.showConsoleProgress", "false")
        # Shuffle/spill files on the project drive (C: on the dev laptop has little free space).
        .config("spark.local.dir", str(ROOT / "tmp" / "spark"))
        .getOrCreate()
    )
