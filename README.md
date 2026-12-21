# nyc-taxi-congestion-analysis

Proyek akhir Analisis Big Data (Kelompok 3): dampak congestion pricing NYC (5 Jan 2025) dan cuaca
terhadap taksi kuning, plus model kemacetan dan permintaan per zona×jam. Semua pemrosesan memakai
Apache Spark (lokal, `local[*]`), notebook memakai marimo, dashboard dibuat di Power BI dari data mart.

## Data
| Sumber | Periode | Lisensi |
|---|---|---|
| [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Q1 2024, Q4 2024, Q1 2025 | NYC.gov Terms of Use |
| [NOAA NCEI Local Climatological Data](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data) (Central Park, LaGuardia, JFK), per jam | Q1 2024, Q4 2024, Q1 2025 | Publik (US Gov) |
| TLC Taxi Zone Lookup + shapefile zona | — | NYC.gov Terms of Use |

## Prasyarat (Windows)
1. **JDK 17**: `winget install EclipseAdoptium.Temurin.17.JDK` (set `JAVA_HOME`; `get_spark()` juga membacanya dari environment Windows).
2. **winutils**: `winutils.exe` dan `hadoop.dll` (Hadoop 3.3.6, dari `cdarlint/winutils`) di `tools/hadoop/bin/`. Dibutuhkan Spark untuk menulis Parquet di Windows.
3. **uv**, lalu `uv sync` (Python 3.12 dipasang otomatis).

## Menjalankan ulang
Jalankan berurutan (sebagai skrip, atau interaktif dengan `uv run marimo edit notebooks/<file>`):

```powershell
uv run python notebooks/01_ingest.py         # unduh data mentah ke data/raw
uv run python notebooks/02_clean_quality.py  # Spark: bersihkan, mutu data -> data/processed/trips
uv run python notebooks/03_zone_hour.py      # Spark: cuaca + tabel zona×jam -> data/processed/zone_hour
uv run python notebooks/04_eda_features.py   # EDA relevansi fitur
uv run python notebooks/05_model_congestion.py  # Model Risiko Kemacetan (XGBoost vs MLP PyTorch DDP)
uv run python notebooks/06_model_demand.py      # Model Prakiraan Permintaan (XGBoost vs Linear Regression)
uv run python notebooks/07_datamart.py          # data mart Power BI -> data/datamart
uv run pytest
```

Kedua model memakai validasi walk-forward expanding bulanan (uji Januari, Februari, Maret 2025) dan
dibandingkan dengan baseline. MLP dilatih terdistribusi (PyTorch DistributedDataParallel) yang diluncurkan
oleh Spark `TorchDistributor`.

## Struktur
- `src/nyc_taxi_congestion_analysis/spark.py` — sesi Spark dan path.
- `src/nyc_taxi_congestion_analysis/cleaning.py` — aturan pembersihan (satu alasan per baris dibuang).
- `src/nyc_taxi_congestion_analysis/modeling.py` — lipatan walk-forward, normal zona dari data latih, metrik.
- `src/nyc_taxi_congestion_analysis/torch_dist.py` — PyTorch terdistribusi via Spark `TorchDistributor`.
- `notebooks/` — pipeline marimo berurutan.
- `data/raw`, `data/processed` (tidak di-commit), `data/datamart` (untuk Power BI).
