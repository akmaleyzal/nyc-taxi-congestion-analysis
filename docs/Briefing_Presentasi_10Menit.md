# Naskah Briefing Presentasi 10 Menit — Tim Mobilitas 23A

**Judul:** Analisis Dampak *Congestion Pricing* (5 Jan 2025) & Cuaca NOAA 3 Stasiun terhadap Mobilitas, Risiko Kemacetan, dan Permintaan Taksi Kuning NYC (`2024Q1`, `2024Q4`, `2025Q1`)  
**Repositori Tim:** `https://github.com/akmaleyzal/nyc-taxi-congestion-analysis`  
**Struktur Wajib:** *What* → *So What* → *Now What* (`2,5 menit × 4 anggota = 10 menit`)

---

## 1. Muhammad Ariq Hibatullah (`23031554064`) — `00:00 – 02:30`
**Fokus:** Masalah Bisnis, Penyelarasan dari Proposal Awal, & Sumber Data B2

- **What:** Kami memproses **31.901.315 perjalanan mentah** taksi kuning NYC pada tiga kuartal (**2024Q1, 2024Q4, 2025Q1**) yang digabungkan dengan data cuaca jam-an **NOAA LCD 3 stasiun** (*Central Park*, *LaGuardia*, *JFK*) berdasarkan centroid shapefile tiap zona (**Komponen B2**), serta definisi resmi **38 zona MTA Congestion Relief Zone (CRZ)**.
- **So What:** Dibanding rancangan Proposal awal (Q1 2025 saja & Open-Meteo 1 titik), penambahan dua kuartal 2024 memberi pembanding pra-kebijakan yang adil tanpa bias libur Tahun Baru 1–4 Januari, sementara 3 stasiun NOAA menangkap perbedaan cuaca Queens/Bandara vs Manhattan.
- **Now What:** Seluruh perubahan metodologi ini didokumentasikan transparan pada Bagian 2 Laporan Akhir dan seluruh keluaran pipeline tersimpan modular (`01_ingest.py`–`07_datamart.py`) menjadi 9 berkas *Data Mart* Parquet/CSV.

---

## 2. Akmal Rizal (`23031554078`) — `02:30 – 05:00`
**Fokus:** Pipeline Spark, Dampak Kebijakan CRZ 5 Jan 2025, & Pengaruh Cuaca

- **What:** Setelah penyaringan satu-alasan di Spark, tersisa **29.634.111 perjalanan bersih (92,89%)**. Hasil lintas kuartal menunjukkan kecepatan rute **`CBD→CBD`** pada `2025Q1` mencapai **`8,39 mph`**, **lebih cepat** daripada `2024Q1` (`8,25 mph`) dan `2024Q4` (`7,43 mph`), meskipun volume harian pasca-5 Januari (`114.273,7` trip/hari) **+15,2%** di atas `2024Q1` dengan pungutan CBD **`$5.470.037,25`**. Cuaca **hujan** konsisten memperlambat laju di semua wilayah (CBD turun `8,86 → 8,53 mph`, Bandara `22,75 → 21,86 mph`).
- **So What:** Kalau hanya melihat 4 hari libur 1–4 Januari 2025 (`10,98 mph`), kita bisa salah menyimpulkan kebijakan memperlambat lalu lintas. Pembanding tahun penuh `2024Q1` dan `2024Q4` justru menunjukkan perbaikan arus inti CBD.
- **Now What:** Pengelola armada tetap perlu menambah *buffer* ETA 10–15% saat hujan di koridor CBD dan Bandara serta fokus mengatur pasokan pada jam paling lambat (**pukul 15.00**, `8,6 mph`).

---

## 3. Michael Fahrudin (`23031554139`) — `05:00 – 07:30`
**Fokus:** Audit Mutu Data, Model XGBoost vs PyTorch DDP vs Demand, & Error Angka

- **What:**
  1. Audit mutu data mengungkap **lonjakan `tarif_negatif`** dari `1,321%` (`2024Q1`) ke **`4,360%` (`2025Q1`)** (+ **`396.133`** baris kembaran pembalik), **`380` anomali `cbd_congestion_fee > 0`** pra-5 Jan (`$285,00`), serta **outlier tarif ekstrem `$863.380,37`** (*skewness* `4.450,48`) karena belum adanya batas atas tarif di `cleaning.py`.
  2. Pada uji *walk-forward* Maret 2025 (`38.198` zona×jam), **SparkXGBClassifier** unggul (**AUC `0,9498`**, **F1 `0,7626`**, Recall `0,8781`) dibanding **MLP PyTorch DDP** (AUC `0,9438`, F1 `0,7408`) dan 4 baseline. Untuk prakiraan permintaan (`43.094` zona×jam), **SparkXGBRegressor** menekan **WAPE ke `14,57%`** (MAE `11,82` trip/jam) vs *Linear Regression* (`18,42%`).
- **So What:** Pembobotan kelas membuat XGBoost masih *over-predict* **`+7,14 pp`** pada Maret 2025 (`30,73%` vs `23,59%` aktual), dengan selisih tertinggi di zona sibuk *East Village* (`+9,67 pp`) dan *Clinton East* (`+9,23 pp`), dibanding *Times Sq* yang cukup terkalibrasi (`+3,33 pp`).
- **Now What:** Tambahkan batas atas tarif di ETL iterasi berikutnya dan lakukan kalibrasi ambang probabilitas (Platt/isotonic) sebelum memakai keluaran risiko macet untuk peringatan dini otomatis.

---

## 4. Fariz Abid (`23031554030`) — `07:30 – 10:00`
**Fokus:** Demo Dashboard Operasional (B7), Rekomendasi *Now What*, & Pemantauan

- **What:** Kami membangun **Operational Mobility Dashboard** satu layar berbasis **Streamlit + Plotly (Komponen B7)** di atas 9 tabel *Data Mart* GitHub (`dashboard/app.py`) dengan 3 filter global (*Periode*, *Wilayah*, *Kondisi Cuaca*), 4 kartu KPI dengan *sparkline* harian, grafik perbandingan rute & cuaca mulai dari 0, tabel audit zona, serta 3 *gauge* performa XGBoost.
- **So What:** Pengambil keputusan dapat mengevaluasi dampak kebijakan, efek cuaca NOAA, dan kalibrasi model dalam satu layar tanpa menulis kode Spark/SQL—sekaligus mempertahankan kompatibilitas *Data Mart* untuk Power BI.
- **Now What (Cara Memantau):**
  1. Pantau `fact_policy_route_weekly` mingguan (target kecepatan `CBD→CBD ≥ 8,2 mph`).
  2. Terapkan siaga ETA hujan saat filter `Cuaca = Hujan` menunjukkan median CBD `< 8,5 mph`.
  3. Audit bias kemacetan (`fact_congestion_pred`) & WAPE permintaan (`model_metrics_demand`) setiap bulan (target bias `≤ ±3 pp`, WAPE `≤ 15%`).

---

## Antisipasi Tanya Jawab Dosen (Q&A)
1. **Mengapa isi laporan berubah dari Proposal awal (Open-Meteo Q1 2025 → NOAA 3 kuartal & XGBoost/PyTorch DDP)?**  
   Ini penyempurnaan metodologi untuk mengatasi dua kelemahan awal yang sudah kami prediksi: pembanding pra-kebijakan 4 hari libur diganti 2 kuartal 2024 penuh, dan 1 stasiun cuaca diperluas ke 3 stasiun NOAA dengan centroid zona. Seluruh perubahan dicatat eksplisit di Bagian 2 Laporan Akhir.
2. **Kenapa kecepatan saat salju terlihat lebih tinggi dari cerah?**  
   Sebagian besar jam bersalju pada periode ini berlangsung malam/dini hari atau akhir pekan dengan kepadatan lalu lintas jauh lebih rendah (volume trip salju di CBD hanya `294 rb` dibanding `15,6 juta` trip kering).
3. **Kenapa masih ada outlier tarif `$863.380,37`?**  
   Aturan `cleaning.py` membuang tarif negatif dan jarak `> 100` mil tetapi belum menerapkan *cap* atas `total_amount`. Kami sengaja melaporkannya jujur di Bagian 4 & 8 sebagai bukti pentingnya penggunaan **median** (tahan outlier).
4. **Kenapa ada selisih 1 baris antara audit PyArrow (`29.634.110`) dan Data Mart Spark (`29.634.111`)?**  
   Hanya 1 baris pada `2024Q4` (`0,000003%`) karena perbedaan penanganan *timezone*/batas *float* di `2024Q4`; baik `2024Q1` (`9.027.545`) maupun `2025Q1` (`10.159.451`) tepat selisih **`0`**.
5. **Di mana bukti reprodusibilitas dashboard?**  
   Jalankan `streamlit run "dashboard/app.py" --theme.base light` dari folder proyek dengan pustaka di `dashboard/requirements.txt`.
