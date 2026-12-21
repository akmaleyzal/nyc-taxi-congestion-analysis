import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import shutil
    import urllib.request
    import zipfile

    import pandas as pd
    import pyarrow.parquet as pq

    from nyc_taxi_congestion_analysis.spark import RAW

    mo.md(
        """
        # 01 · Ingest data mentah

        Sumber:
        - **NYC TLC Yellow Taxi** Q1 2024 (pembanding pra-kebijakan) dan Q1 2025 (pasca congestion pricing 5 Jan 2025), Parquet.
        - **TLC Taxi Zone Lookup** (CSV) dan **shapefile zona** (untuk centroid peta).
        - **NOAA LCD** (Local Climatological Data) hourly, 3 stasiun: Central Park, LaGuardia, JFK.

        File yang sudah ada tidak diunduh ulang.
        """
    )
    return RAW, mo, pd, pq, shutil, urllib, zipfile


@app.cell
def _(RAW, shutil, urllib):
    TLC = "https://d37ci6vzurychx.cloudfront.net"
    NOAA = "https://www.ncei.noaa.gov/access/services/data/v1"
    STATIONS = {"central_park": "72505394728", "laguardia": "72503014732", "jfk": "74486094789"}
    NOAA_TYPES = ",".join([
        "HourlyDryBulbTemperature", "HourlyPrecipitation", "HourlyPresentWeatherType",
        "HourlyVisibility", "HourlyWindSpeed", "HourlyRelativeHumidity",
    ])

    # Q1 2024 = pembanding kebijakan (YoY); Q4 2024 = deret latih bersambung untuk model permintaan;
    # Q1 2025 = data utama pasca congestion pricing.
    PERIODS = {"2024q1": (2024, (1, 2, 3)), "2024q4": (2024, (10, 11, 12)), "2025q1": (2025, (1, 2, 3))}

    files = {}
    for _tag, (_y, _months) in PERIODS.items():
        for _m in _months:
            _name = f"yellow_tripdata_{_y}-{_m:02d}.parquet"
            files[f"taxi/{_name}"] = f"{TLC}/trip-data/{_name}"
        for _st, _sid in STATIONS.items():
            files[f"weather/lcd_{_st}_{_tag}.csv"] = (
                f"{NOAA}?dataset=local-climatological-data&stations={_sid}"
                f"&startDate={_y}-{_months[0]:02d}-01T00:00:00&endDate={_y}-{_months[-1]:02d}-31T23:59:59"
                f"&dataTypes={NOAA_TYPES}&format=csv&units=metric"
            )
    files["zones/taxi_zone_lookup.csv"] = f"{TLC}/misc/taxi_zone_lookup.csv"
    files["zones/taxi_zones.zip"] = f"{TLC}/misc/taxi_zones.zip"

    def download(url, dest):
        if dest.exists() and dest.stat().st_size > 0:
            return "ada"
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (academic project)"})
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
        return "diunduh"

    status = {rel: download(url, RAW / rel) for rel, url in files.items()}
    return STATIONS, files, status


@app.cell
def _(RAW, status, zipfile):
    _shp = RAW / "zones" / "shp"
    if not _shp.exists() and status:
        with zipfile.ZipFile(RAW / "zones" / "taxi_zones.zip") as _z:
            _z.extractall(_shp)
    shp_files = sorted(p.name for p in _shp.rglob("*.shp"))
    return (shp_files,)


@app.cell
def _(RAW, files, mo, pd, pq, status):
    def describe(rel):
        p = RAW / rel
        if p.suffix == ".parquet":
            meta = pq.read_metadata(p)
            rows, cols = meta.num_rows, meta.num_columns
        elif p.suffix == ".csv":
            head = pd.read_csv(p, nrows=0)
            with open(p, encoding="utf-8") as fh:
                rows = sum(1 for _ in fh) - 1
            cols = len(head.columns)
        else:
            rows, cols = None, None
        return {"file": rel, "status": status[rel], "MB": round(p.stat().st_size / 1e6, 2),
                "baris": rows, "kolom": cols}

    inventory = pd.DataFrame([describe(rel) for rel in files])
    _taxi = inventory[inventory.file.str.startswith("taxi/")]
    _by_year = (
        _taxi.assign(periode=_taxi.file.str.extract(r"_(\d{4})-(\d{2})").apply(
            lambda r: f"{r[0]}Q{(int(r[1]) - 1) // 3 + 1}", axis=1))
        .groupby("periode")[["baris", "MB"]].sum().reset_index()
    )
    mo.vstack([
        mo.md("## Inventaris data mentah"),
        mo.ui.table(inventory, selection=None, pagination=False),
        mo.md("### Total taksi per tahun"),
        mo.ui.table(_by_year, selection=None),
    ])
    return (inventory,)


@app.cell
def _(RAW, mo, pq, status):
    # Schema drift: kolom yang tidak ada di sebagian file (2024 belum punya cbd_congestion_fee).
    _schemas = {p.name: set(pq.read_schema(p).names) for p in sorted((RAW / "taxi").glob("*.parquet")) if status}
    _all = set.union(*_schemas.values())
    schema_diff = {name: sorted(_all - cols) for name, cols in _schemas.items()}
    mo.md("## Kolom yang hilang per file\n\n" + "\n".join(f"- `{k}`: {v or '—'}" for k, v in schema_diff.items()))
    return (schema_diff,)


if __name__ == "__main__":
    app.run()
