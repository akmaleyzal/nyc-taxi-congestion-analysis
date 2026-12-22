# nyc-taxi-congestion-analysis — Tim Mobilitas 23A

Proyek akhir Analisis Big Data (**Tim Mobilitas 23A**): dampak *congestion pricing* NYC (**5 Jan 2025**, 38 zona resmi MTA CRZ) dan cuaca **NOAA LCD 3 stasiun** (*Central Park*, *LaGuardia*, *JFK*) terhadap taksi kuning (**2024Q1, 2024Q4, 2025Q1**), ditambah dua model terdistribusi *walk-forward* (Risiko Kemacetan & Prakiraan Permintaan per zona×jam).

**Anggota Kelompok:**
1. Muhammad Ariq Hibatullah (`23031554064`) — *Data Ingestion & Validasi Awal*
2. Akmal Rizal (`23031554078`) — *Pipeline Spark 3 Kuartal & MLlib*
3. Michael Fahrudin (`23031554139`) — *Audit Mutu Data & Rekonsiliasi*
4. Fariz Abid (`23031554030`) — *Dashboard B7 & Briefing*

---

## Data
| Sumber | Periode | Lisensi |
|---|---|---|
| [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Q1 2024, Q4 2024, Q1 2025 (`31.901.315` mentah → `29.634.111` bersih) | NYC.gov Terms of Use |
| [NOAA NCEI Local Climatological Data](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data) (Central Park, LaGuardia, JFK), per jam | Q1 2024, Q4 2024, Q1 2025 | Publik (US Gov) |
| TLC Taxi Zone Lookup + shapefile zona | 265 zona | NYC.gov Terms of Use |

---

## Menjalankan Dashboard Interaktif Streamlit (Cepat, Tanpa Spark)
Dari direktori akar repositori:
```powershell
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```
Lalu buka `http://localhost:8501`. Untuk *deploy* daring gratis via **Streamlit Community Cloud** (`share.streamlit.io`), pilih repo `akmaleyzal/nyc-taxi-congestion-analysis`, branch `main`, *Main file path* `dashboard/app.py`, dan Python `3.12` (menggunakan `dashboard/requirements.txt` & `.streamlit/config.toml`). *Data Mart* pada `data/datamart/` (Parquet & CSV) juga tetap kompatibel langsung diimpor ke **Power BI**.

---

## Prasyarat & Menjalankan Ulang Pipeline Spark Penuh (Windows)
1. **JDK 17**: `winget install EclipseAdoptium.Temurin.17.JDK` (set `JAVA_HOME`; `get_spark()` juga membacanya dari environment Windows).
2. **winutils**: `winutils.exe` dan `hadoop.dll` (Hadoop 3.3.6, dari `cdarlint/winutils`) di `tools/hadoop/bin/`. Dibutuhkan Spark untuk menulis Parquet di Windows.
3. **uv**, lalu `uv sync` (Python 3.12 dipasang otomatis).

```powershell
uv run python notebooks/01_ingest.py            # unduh data mentah ke data/raw
uv run python notebooks/02_clean_quality.py     # Spark: bersihkan, mutu data -> data/processed/trips
uv run python notebooks/03_zone_hour.py         # Spark: cuaca + tabel zona×jam -> data/processed/zone_hour
uv run python notebooks/04_eda_features.py      # EDA relevansi fitur
uv run python notebooks/05_model_congestion.py  # Model Risiko Kemacetan (XGBoost vs MLP PyTorch DDP)
uv run python notebooks/06_model_demand.py      # Model Prakiraan Permintaan (XGBoost vs Linear Regression)
uv run python notebooks/07_datamart.py          # Data mart -> data/datamart
uv run pytest
```

---

## Struktur Repositori & Keluaran UAS
- `src/nyc_taxi_congestion_analysis/` — sesi Spark, aturan pembersihan (`cleaning.py`), lipatan *walk-forward* & metrik (`modeling.py`), dan helper `TorchDistributor` (`torch_dist.py`).
- `notebooks/` — pipeline `marimo` berurutan (`01`–`07`).
- `data/datamart/` — 9 tabel Data Mart Parquet/CSV + `data_quality_summary.csv` & `audit_summary_github.json`.
- `dashboard/` — aplikasi **Operational Mobility Dashboard** (`app.py`, `requirements.txt`, tangkapan layar `dashboard_operasional_utama.png`).
- `figures/` — grafik eksplorasi & tangkapan layar untuk laporan.
- `docs/` — `Laporan_ProyekAkhir_TimMobilitas23A.pdf` (maks 8 hal isi + 1 lampiran), `Proposal_ProyekAkhir_TimMobilitas23A.pdf`, dan `Briefing_Presentasi_10Menit.md`.
- `tests/` — unit test aturan pembersihan (`test_cleaning.py`).
