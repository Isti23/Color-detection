# LAPORAN EVALUASI MACHINE LEARNING COLOR DETECTION

**Tanggal Audit:** 28 November 2026  
**Sifat Audit:** Evaluasi Teknis Menyeluruh (*Read-Only* — tanpa modifikasi kode, tanpa perubahan dataset/label, tanpa pelatihan ulang, dan tanpa menimpa model)  
**Metodologi:** Mengacu pada *best practices* skill `scikit-learn` dan `data-scientist` (validasi berbasis bukti aktual, pengecekan *data leakage* & *training-serving skew*, evaluasi metrik multi-dimensi per kelas, serta pemisahan tegas antara fakta terbukti dan hipotesis).

---

## BAB 1. Ringkasan Proyek dan Sistem

### 1.1 Gambaran Sistem dan Struktur Aktual Workspace

Proyek **Color Detection** merupakan aplikasi web berbasis Streamlit yang bertujuan mengklasifikasikan warna dominan objek ke dalam **11 kelas warna** (`black`, `blue`, `brown`, `green`, `grey`, `orange`, `pink`, `purple`, `red`, `white`, `yellow`) menggunakan **K-Means Clustering (`k=3`)** untuk ekstraksi fitur RGB dan **Support Vector Machine (SVM)** sebagai model klasifikasi.

Hasil pemeriksaan struktur aktual workspace dibandingkan gambaran awal:

| Lokasi / File | Status Aktual | Temuan Penting |
|---|---|---|
| `dataset/` | 11 folder kelas, **4.548 gambar** | Masih menyimpan **3 file duplikat** yang sebelumnya dihapus di Colab pada tahap EDA (`hasil_EDA/*.csv` hanya memuat 4.545 gambar). |
| `hasil_EDA/` | 5 file CSV (`all_split_files.csv`, `distribusi_split.csv`, `train_files.csv`, `validation_files.csv`, `test_files.csv`) | Total 4.545 baris (70% train / 15% val / 15% test). Path di CSV masih menunjuk `/content/dataset_baru/dataset/...` (path Colab). |
| `hasil_preprocessing/` | 6 file `.npy` (`X_train`, `X_val`, `X_test`, `y_train`, `y_val`, `y_test`) | Dimensi fitur `(N, 9)` bertipe `float64`; label 100% sinkron dengan urutan baris pada CSV split. |
| `models/svm_color_model.joblib` | Objek `sklearn.pipeline.Pipeline` (`MinMaxScaler` + `SVC`) | Disimpan dengan **`scikit-learn 1.6.1`**, namun dimuat pada lingkungan lokal **`scikit-learn 1.9.1`** (*menimbulkan `InconsistentVersionWarning`*). |
| `models/metadata.json` | JSON dokumentasi model | Konsisten dengan evaluasi test set (`accuracy: 0.8138`, `f1_macro: 0.8132`), namun tidak menyimpan `f1_weighted`. |
| `notebooks/01_EDA_Data_Preparation.ipynb` | Lengkap dengan output | Dokumentasi inventarisasi, pembersihan 3 duplikat MD5, dan stratified split. |
| `notebooks/02_Preprocessing_Feature_Extraction.ipynb` | **Tidak lengkap (Cell 5 kosong)** | **Kode ekstraksi fitur masal pada Cell 5 hilang/kosong**, hanya menyisakan output log eksekusi. |
| `notebooks/03_Modeling_Evaluation.ipynb` | Lengkap dengan output | Membandingkan KNN, SVM, dan Random Forest pada `X_val`, lalu mengevaluasi SVM terbaik pada `X_test`. |
| `utils/preprocessing.py` | **Dead code** | Berisi `load_and_preprocess_image()`, **tidak pernah diimpor atau dipanggil** oleh `app.py` maupun `utils/prediction.py`. |
| `utils/feature_extraction.py` | Dipakai oleh `utils/prediction.py` | Fungsi `extract_dominant_colors()` membulatkan centroid ke `int` (`np.round().astype(int)`), berbeda dengan `X_train.npy` yang bertipe `float64`. |
| `utils/roi.py` | Dipakai oleh `app.py` | Menyediakan `area_objek_otomatis()` (GrabCut) untuk mode unggah dan `kotak_tengah()` (crop 40% tengah) untuk mode kamera. |
| `utils/prediction.py` | Dipakai oleh `app.py` | Membatasi piksel (`MAX_PIKSEL = 8000`), menjalankan K-Means, menerjemahkan label, dan menghitung `_confidence()` via softmax `decision_function`. |
| `utils/info.py` | Dipakai oleh `app.py` & `utils/prediction.py` | Memuat metadata dan memetakan nama kelas Inggris ke Indonesia (`brown` → `coklat`). |
| `app.py` | Aplikasi Streamlit (879 baris) | Mode unggah (`PIL` → `GrabCut` → `predict_color`) dan mode kamera WebRTC (`kotak_tengah` → resize `160×120` → `predict_color` + voting 5 frame). |
| `requirements.txt` | 8 paket **tanpa pin versi** | `streamlit`, `streamlit-webrtc`, `av`, `opencv-python-headless`, `numpy`, `pillow`, `scikit-learn`, `joblib`. |
| `venv/` | Lingkungan lokal aktif | Python `3.14.5`, `scikit-learn 1.9.1`, `numpy 2.5.5`, `pandas 3.1.1`, `opencv 5.1.0`, `joblib 1.6.0`. |

### 1.2 Ringkasan Eksekutif Temuan Utama

Audit ini menemukan **akar penyebab utama yang terbukti secara empiris** atas keluhan kegagalan deteksi warna cokelat (dan penurunan performa aplikasi secara keseluruhan):

1. **Akar Masalah #1 — *Training-Serving Skew* Ekstrem akibat Background Putih vs ROI Aplikasi (TERBUKTI):**
   * Dataset pelatihan terdiri dari foto katalog e-commerce berlatar putih polos. Pada kelas `brown`, **100,0%** gambar berlatar putih dengan rata-rata **73,1%** (median **75,6%**) piksel gambar berupa putih (`RGB ≥ 240`).
   * Saat ekstraksi fitur training, K-Means dijalankan pada **seluruh gambar tanpa membuang background**, sehingga pada **95,5% data latih `brown`** (275 dari 288 sampel), **Cluster 1 (`C1_R, C1_G, C1_B`) berisi warna putih background `(≈254, 254, 254)`**, sementara warna cokelat objek terdorong ke Cluster 2 (`C2`).
   * Sebaliknya, pada aplikasi (`app.py`), fungsi `area_objek_otomatis()` (GrabCut) dan `kotak_tengah()` **berhasil membuang background putih**, sehingga **Cluster 1 langsung terisi warna cokelat gelap objek**.
   * Akibatnya, model SVM yang belajar bahwa `brown` selalu memiliki `C1 ≈ putih` mengalami kegagalan masif di aplikasi: pada 61 gambar uji `brown`, **Recall anjlok dari 85,25% (full image) menjadi 14,75% (GrabCut ROI)** dan **47,54% (kamera `kotak_tengah`)**. Pada pengujian 12 warna cokelat pekat murni (*solid swatches*), **0 dari 12 (0%)** dikenali sebagai `coklat` tanpa background putih, tetapi **11 dari 12 (91,7%)** langsung dikenali sebagai `coklat` begitu diberi bingkai background putih 50%.
2. **Akar Masalah #2 — Batas Representasi Fitur (9 Fitur RGB Mentah) & *Label Noise* yang Menahan Model di F1 ~81% (TERBUKTI):**
   * Bahkan tanpa *training-serving skew* (pada `X_test.npy`), 3 dari 9 fitur terbuang untuk background putih, hanya memakai ruang warna RGB (tanpa HSV/LAB, tanpa histogram/varians), dan dataset mengandung noise pelabelan serta produk multi-warna. Hal ini menjelaskan mengapa 42,8% data latih menjadi *support vectors* dan Macro F1 tertahan di **81,32%**.
3. **Bukan Akibat *Class Imbalance* (TERBUKTI):**
   * Rasio kelas terbanyak terhadap tersedikit hanya **1,11** (`orange` 438 vs `green` 395), dan `brown` memiliki **411 sampel (9,04%)** — sangat seimbang.

---

## BAB 2. Audit Dataset dan EDA

### 2.1 Distribusi Dataset Aktual

Pemeriksaan dilakukan pada `notebooks/01_EDA_Data_Preparation.ipynb`, seluruh CSV di `hasil_EDA/`, dan isi aktual folder `dataset/`.

| Kelas Warna | File di Disk (`dataset/`) | Train (70%) | Validation (15%) | Test (15%) | Total CSV | % Total | % Train | % Val | % Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `black` | 433 | 302 | 65 | 65 | **432** | 9,50% | 69,91% | 15,05% | 15,05% |
| `blue` | 419 | 293 | 62 | 63 | **418** | 9,20% | 70,10% | 14,83% | 15,07% |
| `brown` | 411 | 288 | 62 | 61 | **411** | 9,04% | 70,07% | 15,09% | 14,84% |
| `green` | 395 | 276 | 60 | 59 | **395** | 8,69% | 69,87% | 15,19% | 14,94% |
| `grey` | 399 | 279 | 60 | 60 | **399** | 8,78% | 69,92% | 15,04% | 15,04% |
| `orange` | 438 | 306 | 66 | 66 | **438** | 9,64% | 69,86% | 15,07% | 15,07% |
| `pink` | 401 | 281 | 60 | 60 | **401** | 8,82% | 70,07% | 14,96% | 14,96% |
| `purple` | 418 | 293 | 62 | 63 | **418** | 9,20% | 70,10% | 14,83% | 15,07% |
| `red` | 418 | 292 | 63 | 63 | **418** | 9,20% | 69,86% | 15,07% | 15,07% |
| `white` | 418 | 293 | 62 | 63 | **418** | 9,20% | 70,10% | 14,83% | 15,07% |
| `yellow` | 398 | 278 | 60 | 59 | **397** | 8,73% | 70,03% | 15,11% | 14,86% |
| **Total** | **4.548** | **3.181** | **682** | **682** | **4.545** | **100,00%** | **69,99%** | **15,01%** | **15,01%** |

**Statistik Distribusi & Kesimpulan *Class Imbalance*:**
* **Total data terpakai (CSV & `.npy`):** **4.545 gambar** (rata-rata **413,18** gambar/kelas, standar deviasi **14,18**).
* **Kelas terbanyak:** `orange` (**438 gambar**, 9,64%).
* **Kelas tersedikit:** `green` (**395 gambar**, 8,69%).
* **Imbalance Ratio (`max / min`):** **1,1089** (selisih hanya 43 gambar atau <1 poin persentase).
* **Kesimpulan:** **Tidak terjadi *class imbalance*.** Kelas `brown` memiliki **411 sampel (9,04%)**, tepat berada di rata-rata distribusi ideal (1/11 = 9,09%). Dengan demikian, kekurangan jumlah sampel **bukan** penyebab gagalnya deteksi warna cokelat.

### 2.2 Evaluasi Kualitas Data, Duplikat, Splitting, dan Potensi *Data Leakage*

1. **Sinkronisasi Disk vs CSV (Temuan Minor):**
   * Folder `dataset/` lokal masih berisi **4.548 file**, yaitu 3 file duplikat yang dihapus di Colab (`black/105239887.jpg`, `blue/105257820 - Copy.jpg`, `yellow/117091306.jpg`) masih tersisa di disk lokal. Ketiganya **tidak masuk** ke `hasil_EDA/*.csv` maupun `.npy`, sehingga tidak mencemari evaluasi saat ini, tetapi berisiko ikut terproses apabila script baru langsung membaca folder `dataset/` tanpa merujuk CSV.
2. **Duplikasi File & *Near-Duplicate*:**
   * **Exact MD5 duplicate dalam 4.545 gambar CSV:** **0 grup (bersih)**.
   * **Overlap nama file antar split (`train ∩ val`, `train ∩ test`, `val ∩ test`):** **0 file (bersih)**.
   * **Perceptual dHash (8×8 grayscale):** Ditemukan **112 grup** (411 file), dengan 65 grup lintas split dan 89 grup lintas kelas. Pemeriksaan visual menunjukkan bahwa ini disebabkan oleh **template katalog produk e-commerce yang seragam** (misalnya foto kacamata/celana dengan siluet dan latar putih identik, tetapi berwarna berbeda), bukan kebocoran gambar identik antar split.
3. **Metode Splitting:**
   * Menggunakan dua tahap `train_test_split` dengan `stratify` dan `random_state=42` (`01_EDA_Data_Preparation.ipynb`, Cell 27): 70% train (3.181), 15% validation (682), 15% test (682). Proporsi tiap kelas terjaga sangat presisi (69,86%–70,10% untuk train; 14,83%–15,19% untuk val; 14,84%–15,07% untuk test). **Tidak ditemukan kebocoran data pada level split.**
4. **Format, Mode Warna, dan Transparansi PNG (Temuan Penting):**
   * Dari 4.545 gambar valid (0 file korup), **4.357** berformat JPG/JPEG mode `RGB` dan **188** berformat PNG mode **`P` (palette) dengan informasi transparansi**, yang seluruhnya terkonsentrasi hanya pada 3 kelas: **`purple` (69)**, **`pink` (61)**, dan **`orange` (58)**.
   * Mayoritas gambar berukuran `224×224` (4.215 gambar / 92,7%), diikuti `360×360` (98) dan `480×480` (95), dengan total 117 variasi dimensi (terkecil `65×40`, terbesar `480×480`).
5. **Dominasi Background Studio Putih & Kurangnya Variasi Kondisi Nyata (Temuan Kritis):**
   * Seluruh dataset adalah foto katalog produk fashion e-commerce dengan pencahayaan studio terang dan latar belakang putih polos — **tidak merepresentasikan kondisi kamera nyata** (pencahayaan redup, bayangan, latar beragam, atau objek memenuhi frame).

| Kelas | Gambar dengan Border Putih >80% | Rata-rata Piksel Putih (`RGB ≥ 240`) | Median Piksel Putih (`RGB ≥ 240`) |
|---|---:|---:|---:|
| **`brown`** | **100,0%** | **73,1%** | **75,6%** |
| `white` | 99,0% | 64,3% | 64,4% |
| `blue` | 99,8% | 62,9% | 65,2% |
| `grey` | 99,2% | 62,4% | 63,1% |
| `red` | 99,5% | 58,1% | 57,5% |
| `yellow` | 99,7% | 56,8% | 54,8% |
| `green` | 99,7% | 53,2% | 51,6% |
| `black` | 77,3% | 51,1% | 59,6% |
| `pink` | 84,0% | 50,3% | 54,0% |
| `orange` | 83,3% | 48,9% | 53,1% |
| `purple` | 75,8% | 48,1% | 54,9% |

6. **Kesalahan Pelabelan (*Labeling Noise*) & Objek Multi-Warna (Terbukti Secara Visual & Kuantitatif):**
   * Pemeriksaan kuantitatif pada 411 gambar `brown` menunjukkan **11 gambar (2,7%)** memiliki saturasi rata-rata `S < 20` (praktis hitam/abu-abu akromatik), **28 gambar (6,8%)** memiliki `S < 30`, **15 gambar (3,6%)** sangat gelap (`V < 60`), dan **19 gambar (4,6%)** memiliki Hue di luar spektrum cokelat hangat (`[330°–360°, 0°–55°]`).
   * Inspeksi visual mengonfirmasi adanya gambar yang secara visual jelas salah label atau sangat ambigu di `dataset/brown/` (seperti ikat pinggang hitam pekat `112860992.jpg`, boot hitam pekat `115276199.jpg`, sepatu abu-abu `117106436.jpg`, kacamata lensa oranye terang `105759450.jpg`) serta banyak produk **multi-warna** pada kelas lain (misalnya sandal bertali hitam tetapi bersol gabus cokelat dominan pada `black/115462239.jpg`, rok motif leopard cokelat-hitam pada `black/116985334.jpg`, dan sandal merah dengan hak kayu cokelat besar pada `red/115490882.jpg`).

---

## BAB 3. Audit Preprocessing dan Feature Extraction

### 3.1 Audit Pipeline Preprocessing

Pemeriksaan mencakup `notebooks/02_Preprocessing_Feature_Extraction.ipynb`, `utils/preprocessing.py`, `utils/feature_extraction.py`, dan array fitur `hasil_preprocessing/*.npy`.

| Aspek Evaluasi | Saat Training (`02_Preprocessing` & `.npy`) | Saat Inference (`app.py` & `utils/`) | Status Kesesuaian |
|---|---|---|---|
| **Dokumentasi kode ekstraksi** | **Cell 5 kosong/terhapus** (hanya output log tersisa). | Tersedia di `utils/feature_extraction.py` & `utils/prediction.py`. | **Tidak Reproducible** |
| **Pembacaan gambar** | OpenCV `cv2.imread()` → `BGR2RGB` (pada Cell 4). | Upload: `PIL.Image.open().convert("RGB")`; Kamera: WebRTC `bgr24` → `BGR2RGB`. | **Berbeda** (terutama pada 188 PNG mode `P` transparan) |
| **Penggunaan `utils/preprocessing.py`** | Tidak ada (berjalan di Colab). | **Tidak pernah diimpor** (*dead code*). | **Tidak Terpakai** |
| **Resize gambar** | Diduga ada resize / smoothing ringan (lihat bukti reverse-engineering di bawah). | Upload: **tidak di-resize** (tapi subsampling acak 8.000 piksel); Kamera: `cv2.resize(160, 120)` lalu subsampling 8.000 piksel. | **Berbeda** |
| **Pemisahan objek (ROI)** | **TIDAK ADA** — seluruh gambar (termasuk 50%–75% background putih) masuk ke K-Means. | Upload: **GrabCut** (`area_objek_otomatis`); Kamera: **Crop 40% tengah** (`kotak_tengah`). | **KRITIS — Berlawanan Total** |
| **Ruang warna** | RGB (`R, G, B`) — terkonfirmasi dari `R >> B` pada kelas `red` dan `B >> R` pada kelas `blue`. | RGB (`R, G, B`). | Konsisten |
| **Normalisasi piksel** | Tidak dinormalisasi saat ekstraksi (skala `0–255`), baru di-scale `MinMaxScaler` di dalam `Pipeline` SVM. | Sama (di-scale oleh `MinMaxScaler` milik pipeline). | Konsisten |
| **Manipulasi Brightness / Saturation** | Tidak ada penyesuaian brightness/saturation/white-balance. | Tidak ada. | Konsisten (namun rentan perubahan cahaya nyata) |
| **Tipe data centroid fitur** | **`float64`** (contoh: `254.30, 254.52, 254.47`). | **`int`** hasil `np.round().astype(int)` di `utils/feature_extraction.py` baris 27, lalu dicast ke `float` di `prediction.py`. | **Berbeda presisi** (dampak minor) |

**Bukti Forensik atas Hilangnya Kode Cell 5 di `02_Preprocessing_Feature_Extraction.ipynb`:**
* Ketika dilakukan rekonstruksi pada 5 sampel pertama `X_train.npy` terhadap gambar asli di disk menggunakan K-Means `k=3` (`random_state=42, n_init=10`), nilai centroid RGB tanpa blur memiliki selisih maksimum `[65.97, 4.12, 39.72, 19.95, 2.10]` (median selisih pada 30 sampel = `19,64`, meski 28/30 Cluster 1 cocok dalam `<5` unit RGB). Menariknya, ketika dicoba `GaussianBlur(5,5)` sebelum K-Means, selisih 5 sampel turun drastis menjadi `[2.41, 11.96, 5.59, 1.10, 3.29]`.
* Karena Cell 5 terhapus, **tidak dapat diverifikasi 100%** apakah ekstraksi fitur asli memakai *Gaussian blur*, resize khusus, atau parameter `KMeans` berbeda. Ini merupakan celah reproduktibilitas serius.

### 3.2 Audit Feature Extraction & Statistik Fitur `.npy`

Setiap gambar direpresentasikan oleh **9 fitur numerik** (`(3181, 9)`, `(682, 9)`, `(682, 9)` tanpa NaN/Inf): 3 centroid warna dominan RGB hasil `KMeans(n_clusters=3)` yang diurutkan dari cluster dengan jumlah piksel terbanyak (`C1`) hingga terkecil (`C3`).

**Statistik Aktual 9 Fitur pada `X_train.npy` (N = 3.181):**

| Fitur | Min | Q10 | Q25 | Median | Q75 | Q90 | Max | Mean | Std | IQR (Q75–Q25) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C1_R`** | 2,31 | 172,69 | **252,11** | **254,09** | **254,51** | 254,71 | 254,95 | 232,85 | 52,67 | **2,40** |
| **`C1_G`** | 5,24 | 112,01 | **251,87** | **254,04** | **254,49** | 254,69 | 254,96 | 226,66 | 60,46 | **2,62** |
| **`C1_B`** | 4,59 | 90,80 | **251,34** | **253,76** | **254,33** | 254,60 | 254,93 | 223,74 | 64,59 | **2,99** |
| `C2_R` | 2,90 | 51,30 | 99,60 | 181,68 | 229,68 | 253,07 | 254,98 | 164,17 | 73,61 | 130,08 |
| `C2_G` | 1,74 | 43,09 | 72,36 | 142,22 | 211,67 | 252,90 | 254,98 | 142,79 | 75,52 | 139,31 |
| `C2_B` | 4,92 | 42,09 | 65,80 | 127,66 | 202,17 | 252,07 | 254,88 | 135,21 | 75,49 | 136,37 |
| `C3_R` | 3,67 | 70,70 | 109,46 | 155,75 | 197,14 | 223,26 | 254,56 | 151,09 | 55,94 | 87,68 |
| `C3_G` | 6,60 | 56,51 | 96,45 | 137,07 | 173,62 | 203,19 | 254,56 | 134,15 | 53,63 | 77,16 |
| `C3_B` | 6,89 | 50,51 | 86,67 | 132,85 | 165,40 | 194,92 | 254,54 | 127,34 | 52,93 | 78,72 |

**Temuan Kritis dari Analisis Fitur:**
1. **Cluster 1 Didominasi Background Putih (Bukan Warna Objek):**
   * Pada `X_train`, **79,0%** seluruh sampel (**77,8%** sampel non-putih) memiliki `C1_R, C1_G, C1_B ≥ 235`. Kondisi identik terjadi di `X_val` (78,3%) dan `X_test` (78,6%).
   * Khusus kelas **`brown`**, sebanyak **95,5%** sampel latih (`275/288`) memiliki `C1 ≥ 245` (background putih), menempati **peringkat #1 tertinggi dari seluruh 11 kelas** (bahkan lebih tinggi dari kelas `white` sebesar 90,1%!).
   * Fakta ini juga menjelaskan anomali yang tercatat pada `03_Modeling_Evaluation.ipynb` Cell 10 di mana `RobustScaler` menghasilkan nilai minimum `-104,84` — karena IQR pada `C1` hanya `2,40`, sehingga nilai piksel gelap menghasilkan `(2,31 - 254,09) / 2,40 = -104,9`!
2. **Kelemahan Representasi Fitur untuk Membedakan Warna Kompleks (Termasuk Cokelat):**
   * **Hanya RGB mentah:** Tidak menggunakan ruang warna **HSV** (yang memisahkan *Hue* dari *Saturation* dan *Value/Brightness*) maupun **CIE LAB** (yang jarak Euclidean-nya mendekati persepsi mata manusia, $\Delta E$).
   * **Tanpa proporsi cluster (*cluster weights*):** `extract_dominant_colors()` hanya mengurutkan centroid berdasarkan ukuran cluster, tetapi **membuang informasi persentase luas masing-masing cluster** (`counts / total`). Cluster 2 yang menguasai 45% gambar diperlakukan identik dengan Cluster 2 yang hanya menguasai 8% gambar.
   * **Tanpa histogram atau statistik sebaran warna:** Standar deviasi warna, distribusi kuantil, dan histogram HSV/LAB tidak dimanfaatkan, sehingga informasi tekstur/gradasi cahaya hilang sepenuhnya.
   * **Mengapa RGB lemah untuk warna cokelat?** Secara fisika dan persepsi warna, **cokelat adalah oranye/merah tua dengan luminansi (Value) rendah dan saturasi (Saturation) menengah**. Di ruang RGB, perubahan kecerahan menggeser ketiga kanal `R, G, B` secara bersamaan, sehingga cokelat gelap mendekati `black` (`R≈G≈B` rendah), cokelat pucat/taupe mendekati `grey`, dan cokelat terang/hangat mendekati `orange` atau `red`. Tanpa pemisahan eksplisit Hue-Saturation-Value atau koordinat kromatisitas `a*–b*` pada CIE LAB, batas keputusan di ruang 9D RGB menjadi sangat sempit dan rentan tumpang tindih.

![Dominasi Background Putih pada Cluster 1](audit_visualisasi/04_dominasi_background_putih_cluster1.png)

---

## BAB 4. Audit Model Machine Learning (SVM)

### 4.1 Konfigurasi Aktual Model Tersimpan (`models/svm_color_model.joblib`)

Inspeksi langsung (read-only) terhadap objek `.joblib` mengonfirmasi struktur dan parameter berikut:

* **Tipe Objek:** `sklearn.pipeline.Pipeline` dengan 2 tahap:
  1. `scaler`: `MinMaxScaler(feature_range=(0, 1), clip=False)` — di-`fit` hanya pada `X_train` (`data_min_` = `[2.307, ..., 6.895]`, `data_max_` = `[254.954, ..., 254.535]`) → **bebas *data leakage* pada tahap scaling**.
  2. `svm`: `SVC(C=10, kernel='poly', degree=3, gamma='scale', coef0=1, decision_function_shape='ovr', class_weight=None, probability=False, random_state=None, tol=0.001, shrinking=True)`.
* **Jumlah Support Vectors:** **1.363 dari 3.181 sampel latih (42,8%)** menjadi *support vectors*. Rasio >40% mengindikasikan **tumpang tindih (*class overlap*) yang cukup tinggi** di ruang fitur 9D RGB. Distribusi *support vectors* per kelas: `grey` (177), `orange` (155), `pink` (154), `brown` (139), `purple` (139), `white` (125), `blue` (110), `black` (109), `red` (92), `green` (89), `yellow` (74).
* **Peringatan Kompatibilitas Versi:** Artefak `.joblib` diserialisasi menggunakan **`scikit-learn 1.6.1`** (lingkungan Colab), sedangkan `venv` lokal memakai **`scikit-learn 1.9.1`**. Memuat model lintas versi minor mengeluarkan `InconsistentVersionWarning` dan tidak direkomendasikan untuk produksi.

### 4.2 Evaluasi Metodologi Training dan Hyperparameter Tuning

Berdasarkan audit `notebooks/03_Modeling_Evaluation.ipynb`:
* **Hal yang Sudah Baik:**
  * Pemisahan ketat `X_train` / `X_val` / `X_test` (`X_test` benar-benar disimpan hanya untuk evaluasi akhir).
  * Menggunakan `Pipeline` di dalam `GridSearchCV` (scaling dilakukan per fold, mencegah *cross-validation leakage*).
  * Menggunakan `StratifiedKFold(shuffle=True, random_state=42)` dan metrik seleksi `f1_macro` (bukan sekadar accuracy).
  * Membandingkan 3 keluarga algoritma pada `X_val`: **SVM Tuned** (Macro F1 **81,42%**) > **Random Forest Tuned** (**73,38%**) > **KNN Tuned** (**69,90%**).
* **Kelemahan Metodologi Tuning yang Ditemukan:**
  1. **Grid SVM terlalu sempit & hanya menguji kernel `poly`:** `GridSearchCV` (Cell 34) hanya men-tuning `kernel='poly'` (`C: [0.1, 1, 10]`, `degree: [2, 3, 4]`, `gamma: ['scale', 'auto']`, `coef0: [0, 1]`). Kernel `rbf` **tidak pernah di-tuning** (hanya diuji dengan default `C=1` pada Cell 31, padahal RBF sangat sensitif terhadap `C` dan `gamma`).
  2. **Parameter `C=10` mentok di batas atas grid:** Karena nilai terbaik berada di ujung ruang pencarian `[0.1, 1, 10]`, nilai `C` yang lebih tinggi (`30, 50, 100`) belum pernah dieksplorasi.
  3. **Hanya menggunakan 3-Fold CV (`n_splits=3`)** untuk SVM dan RF (sedangkan KNN memakai 5-Fold), sehingga varians estimasi CV lebih tinggi.
  4. **Tidak ada `random_state` pada `SVC` di Cell 34** (meski `SVC` dengan `probability=False` umumnya deterministik, tidak konsisten dengan Cell 31 yang menyetel `random_state=42`).
  5. **Tidak menguji `probability=True` atau kalibrasi probabilitas (`CalibratedClassifierCV`)**, yang berdampak langsung pada tidak akuratnya skor *confidence* di aplikasi.
  6. **Tidak ada penanganan `class_weight='balanced'`** (walau dataset seimbang, beberapa kelas seperti `grey` dan `purple` jauh lebih sulit dipisahkan sehingga *error-cost* tidak seragam).

### 4.3 Rekalkulasi Metrik Lengkap (Train vs Validation vs Test)

Seluruh metrik berikut **dihitung ulang secara langsung (read-only)** dari prediksi model tersimpan `models/svm_color_model.joblib` terhadap `X_train.npy`, `X_val.npy`, dan `X_test.npy`.

| Subset Data | N | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) |
|---|---:|---:|---:|---:|---:|---:|
| **Train Set** | 3.181 | **86,04%** | 86,31% | 86,06% | **86,09%** | 86,11% |
| **Validation Set** | 682 | **81,38%** | 81,60% | 81,40% | **81,42%** | 81,40% |
| **Test Set** | 682 | **81,38%** | 81,73% | 81,43% | **81,32%** | 81,29% |

**Diagnosis Overfitting vs Underfitting:**
* Selisih Macro F1 antara Train (`86,09%`) dan Validation/Test (`81,42%` / `81,32%`) hanya **4,67–4,77 poin persentase**, sementara Validation dan Test hampir identik (selisih `0,10%`).
* **Kesimpulan:** Model **tidak mengalami overfitting berat**, melainkan mengalami **underfitting / batas kapasitas representasi (*representational bottleneck*)** — bahkan pada data latih sendiri, SVM hanya mampu mencapai 86,04% karena informasi fitur 9D RGB dan *label noise* memang tidak cukup memisahkan ke-11 kelas secara bersih.

### 4.4 Classification Report Lengkap pada Test Set (N = 682)

| Kelas | Precision | Recall | F1-Score (Test) | F1-Score (Val) | F1-Score (Train) | Support (Test) |
|---|---:|---:|---:|---:|---:|---:|
| `green` | 0,8689 | 0,8983 | **0,8833** | 0,8780 | 0,9167 | 59 |
| `blue` | 0,8310 | 0,9365 | **0,8806** | 0,8387 | 0,8727 | 63 |
| `red` | 0,8852 | 0,8571 | **0,8710** | 0,8430 | 0,9228 | 63 |
| `yellow` | 0,9231 | 0,8136 | **0,8649** | 0,8889 | 0,9290 | 59 |
| `black` | 0,8116 | 0,8615 | **0,8358** | 0,8321 | 0,9088 | 65 |
| **`brown`** | **0,7536** | **0,8525** | **0,8000** | **0,7603** | **0,8182** | **61** |
| `pink` | 0,7538 | 0,8167 | **0,7840** | 0,7563 | 0,8014 | 60 |
| `orange` | 0,8065 | 0,7576 | **0,7812** | 0,7481 | 0,8403 | 66 |
| `white` | 0,7833 | 0,7460 | **0,7642** | 0,8571 | 0,8609 | 63 |
| `grey` | 0,7188 | 0,7667 | **0,7419** | 0,7302 | 0,7559 | 60 |
| `purple` | 0,8542 | 0,6508 | **0,7387** | 0,8235 | 0,8432 | 63 |
| **Macro Avg** | **0,8173** | **0,8143** | **0,8132** | **0,8142** | **0,8609** | **682** |
| **Weighted Avg** | **0,8172** | **0,8138** | **0,8129** | **0,8140** | **0,8611** | **682** |

### 4.5 Confusion Matrix Test Set (N = 682)

| True \ Pred | `black` | `blue` | `brown` | `green` | `grey` | `orange` | `pink` | `purple` | `red` | `white` | `yellow` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`black`** | **56** | 0 | 4 | 0 | 3 | 0 | 0 | 0 | 1 | 1 | 0 |
| **`blue`** | 0 | **59** | 0 | 1 | 1 | 0 | 0 | 2 | 0 | 0 | 0 |
| **`brown`** | **3** | 0 | **52** | 0 | **3** | **2** | 0 | **1** | 0 | 0 | 0 |
| **`green`** | 1 | 1 | 1 | **53** | 2 | 0 | 0 | 0 | 0 | 0 | 1 |
| **`grey`** | 2 | 3 | 1 | 0 | **46** | 0 | 0 | 1 | 0 | 6 | 1 |
| **`orange`** | 1 | 0 | 3 | 0 | 0 | **50** | 7 | 0 | 3 | 0 | 2 |
| **`pink`** | 1 | 0 | 2 | 0 | 0 | 2 | **49** | 0 | 3 | 3 | 0 |
| **`purple`** | 3 | 7 | 1 | 1 | 4 | 0 | 4 | **41** | 0 | 2 | 0 |
| **`red`** | 0 | 0 | 3 | 0 | 0 | 4 | 1 | 1 | **54** | 0 | 0 |
| **`white`** | 2 | 1 | 1 | 2 | 4 | 0 | 4 | 2 | 0 | **47** | 0 |
| **`yellow`** | 0 | 0 | 1 | 4 | 1 | 4 | 0 | 0 | 0 | 1 | **48** |

![Confusion Matrix SVM Test Set](audit_visualisasi/05_confusion_matrix_svm_test.png)

---

## BAB 5. Investigasi Khusus Kelas Brown

Bagian ini menjawab pertanyaan prioritas utama: **mengapa warna cokelat — bahkan cokelat pekat yang sangat jelas secara visual — gagal dideteksi dengan benar saat pengujian?**

### 5.1 Analisis Distribusi Warna Aktual Kelas `brown` (N = 411)

Untuk mengukur warna objek sebenarnya (tanpa terdistorsi 73,1% background putih), statistik RGB dan HSV dihitung pada seluruh piksel non-putih (`tidak semua kanal ≥ 240`) dari 411 gambar `dataset/brown/`:

| Komponen | Mean | Std | Min | P05 | P25 | Median (P50) | P75 | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R** (0–255) | 114,98 | 35,22 | 41,19 | 62,38 | 86,26 | 113,22 | 141,04 | 174,84 | 216,22 |
| **G** (0–255) | 92,79 | 30,68 | 34,42 | 50,60 | 68,10 | 89,25 | 113,17 | 149,69 | 207,03 |
| **B** (0–255) | 78,80 | 28,76 | 26,34 | 43,77 | 57,89 | 73,50 | 94,40 | 134,81 | 193,60 |
| **Hue** (0°–360°) | 47,97* | 82,60* | 0,00 | 7,49 | **18,07** | **24,26** | **31,42** | 332,85 | 359,88 |
| **Saturation** (0–255) | 86,43 | 40,19 | 0,00 | 26,66 | 57,15 | 80,95 | 113,22 | 156,59 | 208,57 |
| **Value / Brightness** (0–255) | 115,41 | 35,26 | 41,41 | 62,39 | 86,44 | 113,48 | 142,02 | 175,28 | 216,30 |

*\*Catatan: Mean & Std linear Hue membesar karena efek wrap-around lingkaran 0°/360° (beberapa sampel cokelat kemerahan berada di 330°–359°). Kuartil tengah Hue sangat terpusat di **18,1°–31,4°** (median **24,3°**), persis pada pita oranye-hangat dengan Value sedang-rendah (`86–142`) dan Saturation sedang (`57–113`).*

Sementara itu, pada **fitur `.npy` aktual yang diterima SVM** (`X_all`, N=411):
* **Mean `C1` (Cluster 1):** `(248.0, 246.7, 245.6)` → **didominasi background putih!**
* **Mean `C2` (Cluster 2):** `(115.6, 93.0, 79.3)` → baru mewakili warna cokelat objek.
* **Mean `C3` (Cluster 3):** `(140.6, 124.3, 112.7)` → campuran bayangan, pantulan cahaya, dan pinggiran objek.

### 5.2 Perbandingan `brown` dengan Kelas Warna Lainnya

| Kelas | Obj Mean RGB `(R, G, B)` | Hue Median | Sat Mean | Val Mean | Jarak Centroid 9D (Scaled) dari `brown` | Mean NN-Dist 9D dari `brown` | Jarak Centroid RGB Objek dari `brown` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`brown`** | `(115.0, 92.8, 78.8)` | **24,3°** | **86,4** | **115,4** | 0,0000 | 0,0000 | 0,00 |
| **`black`** | `(72.1, 70.1, 68.7)` | 65,9° | 20,8 | 73,8 | **0,3360 (#1 terdekat)** | 0,1652 | 49,56 |
| **`red`** | `(173.0, 63.6, 70.2)` | 351,4° | 168,4 | 173,8 | **0,3810 (#2)** | 0,1614 | 65,54 |
| `blue` | `(108.2, 125.9, 150.1)` | 216,0° | 85,1 | 151,7 | 0,4125 (#3) | 0,1744 | 78,92 |
| **`grey`** | `(143.4, 142.3, 141.1)` | 92,1° | 15,5 | 146,1 | **0,4198 (#4)** | 0,1421 | 84,46 |
| `green` | `(92.8, 123.0, 98.5)` | 128,9° | 100,0 | 125,0 | 0,4215 (#5) | **0,1256** | **42,33** |
| `purple` | `(132.1, 112.6, 135.7)` | 281,1° | 80,5 | 148,6 | 0,4619 (#6) | 0,1348 | 62,63 |
| **`orange`** | `(202.9, 124.6, 92.7)` | **19,1°** | **141,1** | **204,9** | 0,5139 (#7) | 0,1697 | 94,54 |
| **`pink`** | `(199.6, 153.0, 151.1)` | **21,0°** | **74,9** | **201,2** | 0,6177 (#8) | 0,1876 | 126,61 |
| `yellow` | `(215.5, 195.7, 111.6)` | 49,8° | 125,9 | 216,8 | 0,7197 (#9) | 0,2035 | 147,58 |
| `white` | `(213.3, 211.5, 208.9)` | 54,8° | 12,3 | 215,5 | 0,8918 (#10) | 0,2211 | 201,69 |

**Analisis Kemiripan Fitur:**
* Di **ruang 9D RGB ter-scale** yang digunakan SVM, kelas paling berdekatan dengan `brown` adalah **`black`** (0,3360), **`red`** (0,3810), dan **`grey`** (0,4198).
* Di **ruang HSV**, **`brown` (Hue median 24,3°)** memiliki **Hue yang hampir identik dengan `orange` (19,1°) dan `pink` (21,0°)**! Yang membedakan ketiganya adalah **Value (kecerahan)** dan **Saturation**: `brown` memiliki Value rendah (`115,4`) dibanding `orange` (`204,9`) dan `pink` (`201,2`), serta Saturation jauh lebih tinggi (`86,4`) dibanding `black` (`20,8`) dan `grey` (`15,5`). Artinya, **kombinasi `(H, S, V)` mampu memisahkan `brown` dari `black`/`grey` (via `S`) sekaligus dari `orange`/`pink` (via `V`)**, sesuatu yang tidak dieksplisitkan oleh 9 fitur RGB saat ini.

### 5.3 Analisis Kesalahan Prediksi `brown` pada Dataset Evaluasi (Val & Test)

* **Validation Set (`N_brown = 62`):** TP = **46**, FN = **16**, FP = **13** (Precision 77,97%, Recall 74,19%, F1 76,03%).
  * 16 FN diprediksi sebagai: `black` (5), `grey` (4), `green` (2), `white` (2), `orange` (1), `yellow` (1), `pink` (1).
  * 13 FP berasal dari kelas asli: `yellow` (4), `pink` (4), `orange` (3), `red` (1), `blue` (1).
* **Test Set (`N_brown = 61`):** TP = **52**, FN = **9**, FP = **17** (Precision 75,36%, Recall 85,25%, F1 80,00%).
  * 9 FN diprediksi sebagai: `black` (3), `grey` (3), `orange` (2), `purple` (1).
  * 17 FP berasal dari kelas asli: `black` (4), `red` (3), `orange` (3), `pink` (2), `purple` (1), `grey` (1), `green` (1), `yellow` (1), `white` (1).

**Rincian Seluruh 9 Sampel False Negative `brown` pada Test Set (`X_test.npy`):**

| No | File | Prediksi | `C1 (R,G,B)` | `C2 (R,G,B)` | `C3 (R,G,B)` | Hasil Inspeksi Visual Aktual |
|---|---|---|---|---|---|---|
| 1 | `112860992.jpg` | `black` | `(255, 255, 255)` | `(51, 50, 48)` | `(158, 154, 148)` | **Labeling noise:** Ikat pinggang hitam pekat (`R≈G≈B`). |
| 2 | `115276199.jpg` | `black` | `(255, 255, 255)` | `(46, 46, 46)` | `(182, 182, 182)` | **Labeling noise:** Sepatu boot hitam pekat murni (`R=G=B=45.5`). |
| 3 | `115489597.jpg` | `black` | `(254, 254, 254)` | `(107, 100, 93)` | `(36, 34, 32)` | Sepatu hak cokelat-abu sangat gelap (*dark taupe*), dekat `black`. |
| 4 | `105674841.jpg` | `grey` | `(255, 255, 255)` | `(97, 92, 85)` | `(201, 199, 196)` | Kacamata tipis; objek didominasi lensa abu-abu gelap (>85% putih). |
| 5 | `117106436.jpg` | `grey` | `(254, 254, 254)` | `(82, 72, 76)` | `(162, 155, 162)` | **Labeling noise:** Sepatu kets abu-abu dengan aksen merah marun. |
| 6 | `110019730.jpg` | `grey` | `(255, 255, 254)` | `(67, 65, 68)` | `(141, 125, 111)` | Kacamata berlensa gelap akromatik; bingkai cokelat sangat tipis. |
| 7 | `117129836.jpg` | `orange` | **`(203, 123, 64)`** | `(253, 252, 249)` | `(31, 35, 58)` | Sweater oranye-karat (*rust*) dengan huruf 'A' biru; **satu-satunya sampel uji `brown` dengan `C1 != putih`!** |
| 8 | `105759450.jpg` | `orange` | `(254, 254, 253)` | `(247, 65, 44)` | `(103, 79, 70)` | **Labeling noise:** Kacamata dengan lensa oranye menyala sangat dominan. |
| 9 | `105767700.jpg` | `purple` | `(255, 255, 255)` | `(147, 133, 136)` | `(84, 66, 69)` | Kacamata tipis bermotif hitam-putih dengan lensa ungu-cokelat. |

![9 Sampel False Negative Brown pada Test Set](audit_visualisasi/01_false_negative_brown_test.png)

### 5.4 Penemuan Utama: Mengapa Cokelat Pekat Gagal Total Saat Diuji di Aplikasi?

Di atas kertas (`X_test.npy`), `brown` terlihat cukup baik (Recall **85,25%**, F1 **80,00%**). Namun **mengapa saat pengguna menguji objek cokelat pekat di aplikasi, model justru gagal total?**

Audit melakukan **dua eksperimen simulasi read-only** menggunakan fungsi `predict_color()`, `area_objek_otomatis()`, dan `kotak_tengah()` yang persis dipakai di `app.py`:

#### Bukti Empiris A — Simulasi 12 Warna Cokelat Murni (*Solid Swatches* vs Background Putih 50%)

| Nama Nuansa Cokelat | Nilai RGB | Prediksi Tanpa Background Putih (Simulasi ROI / Kamera `app.py`) | Conf | Prediksi Dengan Background Putih 50% (Seperti Dataset Training) | Conf |
|---|---|---|---:|---|---:|
| Dark Chocolate | `(60, 30, 15)` | **`hitam`** (SALAH) | 74,5% | **`coklat`** (BENAR) | 79,7% |
| Espresso Brown | `(75, 45, 25)` | **`hitam`** (SALAH) | 74,4% | **`coklat`** (BENAR) | 79,7% |
| Dark Brown | `(90, 50, 20)` | **`hitam`** (SALAH) | 39,0% | **`coklat`** (BENAR) | 63,7% |
| Warm Dark Brown | `(85, 55, 35)` | **`hitam`** (SALAH) | 74,4% | **`coklat`** (BENAR) | 81,0% |
| Saddle Brown | `(139, 69, 19)` | **`oranye`** (SALAH) | 74,4% | **`coklat`** (BENAR) | 63,4% |
| Chocolate | `(123, 63, 0)` | **`oranye`** (SALAH) | 67,0% | **`coklat`** (BENAR) | 63,6% |
| Sienna | `(160, 82, 45)` | **`oranye`** (SALAH) | 67,1% | **`coklat`** (BENAR) | 64,2% |
| Coffee Brown | `(111, 78, 55)` | **`oranye`** (SALAH) | 63,3% | **`coklat`** (BENAR) | 69,0% |
| Wood Brown | `(150, 111, 51)` | **`oranye`** (SALAH) | 67,8% | `kuning` (salah) | 65,7% |
| Tan / Light Brown | `(181, 137, 94)` | **`oranye`** (SALAH) | 68,4% | **`coklat`** (BENAR) | 63,8% |
| Chestnut Brown | `(149, 69, 53)` | **`pink`** (SALAH) | 67,2% | **`coklat`** (BENAR) | 63,5% |
| Taupe Brown | `(120, 95, 80)` | **`pink`** (SALAH) | 63,5% | **`coklat`** (BENAR) | 68,9% |
| **Tingkat Keberhasilan** | | **0 / 12 (0,0%)** | | **11 / 12 (91,7%)** | |

#### Bukti Empiris B — Evaluasi Seluruh 682 Gambar Test Set (61 `brown`) Melalui Pipeline `app.py`

| Pipeline Evaluasi | Overall Accuracy | Overall Macro F1 | Brown Precision | **Brown Recall** | **Brown F1** | Distribusi Prediksi 61 Gambar `brown` |
|---|---:|---:|---:|---:|---:|---|
| 1. Saved `X_test.npy` (Training Pipeline) | **81,38%** | **81,32%** | 75,36% | **85,25%** | **80,00%** | `brown`: 52, `black`: 3, `grey`: 3, `orange`: 2, `purple`: 1 |
| 2. `predict_color(full_image)` (Tanpa ROI) | **81,38%** | **81,29%** | 71,62% | **86,89%** | **78,52%** | `brown`: 53, `black`: 3, `grey`: 3, `orange`: 2 |
| 3. `app.py` Kamera (`kotak_tengah` 40%) | **57,33%** | **56,25%** | 82,86% | **47,54%** | **60,42%** | `brown`: 29, **`black`: 22**, `orange`: 3, `green`: 2, `grey`: 2, `pink`: 2, `yellow`: 1 |
| 4. `app.py` Upload (`GrabCut ROI`) | **49,56%** | **44,84%** | 100,00% | **14,75%** | **25,71%** | **`black`: 34**, **`brown`: 9**, `orange`: 8, `pink`: 6, `grey`: 2, `purple`: 1, `green`: 1 |

**Penjelasan Mekanisme Matematis (Terbukti):**
1. Karena **95,5%** data latih `brown` (`275/288`) memiliki `C1 ≈ (254, 254, 254)` dan **hanya 13 sampel (4,5%)** yang memiliki `C1 != putih`, polinomial SVM (`degree=3`) mempelajari wilayah keputusan `brown` hampir secara eksklusif pada irisan ruang fitur di mana **`C1` bernilai mendekati `1.0` (putih)** dan `C2` berwarna cokelat.
2. Pada kelas `black` (34,4%), `orange` (29,4%), dan `pink` (29,2%), proporsi sampel latih dengan `C1 != putih` jauh lebih banyak.
3. Ketika `area_objek_otomatis()` (GrabCut) di `app.py` bekerja dengan baik — menyisakan hanya objek di tengah (**median luas mask 22,0%** pada gambar `brown`, membuang ~78% background putih) — **warna cokelat objek berpindah dari `C2` ke `C1`!**
4. Begitu `C1` tidak lagi putih (`C1 ≈ (56, 44, 39)` atau `(134, 94, 59)`), vektor fitur langsung jatuh ke wilayah ruang fitur milik **`black`** (untuk cokelat tua/pekat — 34 dari 61 gambar!), **`orange`** (untuk cokelat hangat — 8 gambar), atau **`pink`** (untuk cokelat kemerahan/taupe — 6 gambar).
5. Efek *training-serving skew* ini juga menghancurkan kelas lain pada mode Upload GrabCut: F1 `grey` anjlok ke **8,70%**, `red` ke **8,96%**, `blue` ke **40,96%**, dan `green` ke **41,03%**.

![Dampak Training-Serving Skew pada Performa Model](audit_visualisasi/03_grafik_dampak_training_serving_skew.png)

![Bukti Visual GrabCut ROI Mengubah Prediksi Brown menjadi Hitam/Oranye/Pink](audit_visualisasi/02_bukti_visual_grabcut_skew_brown.png)

### 5.5 Pemisahan Tegas: Fakta Terbukti vs Hipotesis yang Perlu Eksperimen

* **Fakta yang TERBUKTI Secara Empiris:**
  1. **Training-Serving Skew (Background Putih di Training vs GrabCut/ROI di Inference)** adalah penyebab utama kegagalan deteksi cokelat di aplikasi (Brown Recall anjlok dari `85,25%` → `14,75%` pada Upload GrabCut dan `0/12` pada swatch cokelat murni).
  2. **Dataset tidak mengalami *class imbalance*** (`brown` = 411 sampel / 9,04%; rasio max/min = 1,11).
  3. **95,5% sampel latih `brown`** memiliki fitur Cluster 1 berupa background putih (`RGB ≥ 245`), sehingga SVM hampir tidak pernah melihat warna cokelat di posisi fitur `C1` (di Test set hanya ada 1 sampel `brown` dengan `C1 != putih`, dan Recall-nya `0%`).
  4. **Terdapat *labeling noise* dan produk multi-warna** pada `dataset/brown/` (5 dari 9 FN test set `brown` terbukti secara visual salah label atau multi-warna dominan warna lain; 2,7% seluruh sampel `brown` memiliki `S < 20`).
  5. **Skor keyakinan (`confidence`) di aplikasi menyesatkan** (contoh: Dark Chocolate diprediksi `hitam 74,5%`) karena dihitung dengan softmax langsung di atas output `decision_function` OVR SVM yang tidak terkalibrasi.
* **Hipotesis yang Masih Membutuhkan Eksperimen Terkontrol:**
  1. *Hipotesis A:* Jika background putih dibuang **secara konsisten saat training maupun inference** (menggunakan mask objek/ROI yang identik), apakah Recall `brown` di aplikasi akan naik drastis sekaligus menaikkan Macro F1 dari 81%? *(Sangat kuat, namun besaran peningkatannya harus diuji melalui eksperimen terkontrol).*
  2. *Hipotesis B:* Seberapa besar tambahan peningkatan F1 (terutama pada `brown`, `grey`, `purple`, `orange`) apabila fitur diperkaya dengan **HSV + CIE LAB + bobot proporsi cluster + statistik mean/std/histogram**?
  3. *Hipotesis C:* Apakah **SVM kernel RBF ter-tuning (`C`, `gamma`)** atau ensemble (LightGBM/Random Forest/ExtraTrees) pada fitur baru yang bersih dari background akan mengungguli SVM Polynomial?
  4. *Hipotesis D:* Seberapa besar dampak pembersihan/re-labeling sampel noisy dan penambahan foto non-studio (pencahayaan alami/redup) terhadap generalisasi kamera real-time?

---

## BAB 6. Audit Prediction dan ROI

### 6.1 Diagram Alur Aktual (Training vs Aplikasi)

```mermaid
flowchart TD
    subgraph TRAIN["ALUR TRAINING (Notebook 02 & 03)"]
        T1["Gambar Dataset Katalog (224x224, ~73% BG Putih)"] --> T2["cv2.imread -> BGR2RGB (Tanpa ROI / Tanpa Hapus BG)"]
        T2 --> T3["K-Means k=3 pada SELURUH PIKSEL -> float64 (C1=Putih, C2=Objek, C3=Bayangan)"]
        T3 --> T4["MinMaxScaler.fit_transform(X_train)"]
        T4 --> T5["SVC(kernel='poly', C=10, degree=3, coef0=1, prob=False)"]
        T5 --> T6["models/svm_color_model.joblib (sklearn 1.6.1)"]
    end

    subgraph UPLOAD["ALUR INFERENCE 1: UPLOAD GAMBAR (app.py)"]
        U1["st.file_uploader -> PIL.Image.convert('RGB')"] --> U2["utils/roi.py: area_objek_otomatis() (GrabCut 4 iter, fallback kotak_tengah 40%)"]
        U2 --> U3["Piksel Foreground SAJA (~22% area, BG Putih TERBUANG)"]
        U3 --> U4["utils/prediction.py: Subsampling MAX_PIKSEL=8000 (RandomState 0)"]
        U4 --> U5["utils/feature_extraction.py: K-Means k=3 -> round().astype(int) (C1=Objek Cokelat!)"]
        U5 --> U6["Pipeline (MinMaxScaler + SVC) -> Prediksi SALAH (Hitam/Oranye/Pink)"]
        U6 --> U7["_confidence(): Softmax(decision_function OVR) -> Skor tinggi palsu (~65-75%)"]
    end

    subgraph CAM["ALUR INFERENCE 2: KAMERA WEBRTC (app.py)"]
        C1["Frame WebRTC bgr24 (640x480)"] --> C2["utils/roi.py: kotak_tengah(frac=0.4) + BGR2RGB + resize(160,120)"]
        C2 --> C3["Piksel Area Tengah (Tanpa BG Putih Studio)"]
        C3 --> U4
        U7 --> C4["ColorProcessor._stabilkan(): Voting mayoritas 5 frame terakhir"]
    end
```

### 6.2 Hasil Pemeriksaan 8 Aspek Pipeline Inference

1. **Apakah ROI mengambil area objek dengan benar?**
   * Pada gambar katalog produk di tengah layar, `area_objek_otomatis()` (`utils/roi.py:12–46`) bekerja cukup akurat (GrabCut dengan `rect=(10%, 10%, 80%, 80%)`, menghasilkan mask rata-rata 24,9% / median 22,0% untuk kelas `brown`). Pada foto nyata dengan background kompleks atau objek di pinggir, asumsi `rect` tengah bisa meleset dan jatuh ke *fallback* `kotak_tengah(frac=0.4)`.
2. **Apakah background ikut dihitung?**
   * **Saat Training:** **YA** — 50%–75% background putih ikut dihitung sehingga menguasai Cluster 1!
   * **Saat Inference Upload (GrabCut):** **TIDAK** — background dibuang, justru memicu *distribution shift* fatal.
   * **Saat Inference Kamera (`kotak_tengah` 40%):** Tergantung ukuran objek relatif terhadap kotak 40%; jika objek kecil, background meja/dinding tetap masuk; jika objek memenuhi kotak, tidak ada background putih dan prediksi `brown` gagal.
3. **Apakah preprocessing prediction sama dengan training?**
   * **TIDAK SAMA.** Terdapat 4 perbedaan nyata: (a) ROI/GrabCut hanya ada di inference, (b) `utils/preprocessing.py` tidak dipanggil sama sekali, (c) `PIL` vs `OpenCV` pada gambar unggahan, (d) subsampling `MAX_PIKSEL = 8000` + pembulatan `int` di `extract_dominant_colors()` vs `float64` full pixels (dan dugaan blur di Cell 5 Colab). *Catatan penting:* pengujian `predict_color(full_image)` tanpa ROI tetap mencapai Accuracy `81,38%` dan Macro F1 `81,29%`, yang membuktikan bahwa **perbedaan subsampling 8000 piksel & pembulatan `int` hanya berdampak sangat kecil (~0,03% F1), sedangkan ROI/GrabCut-lah penyebab penurunan masif -36,48% Macro F1!**
4. **Apakah urutan fitur konsisten?**
   * Secara sintaksis konsisten (`[C1_R, C1_G, C1_B, C2_R, C2_G, C2_B, C3_R, C3_G, C3_B]`, diurutkan dari cluster terbesar), tetapi **secara semantik bergeser total** karena `C1` di training berarti *background putih*, sedangkan `C1` di inference berarti *warna utama objek*.
5. **Apakah jumlah fitur sesuai dengan model?**
   * Ya, selalu 9 fitur. Bahkan `utils/prediction.py:100–106` sudah memiliki pengaman duplikasi `warna[:1]` bila gambar seragam menghasilkan `<3` cluster.
6. **Apakah label mapping sudah benar?**
   * Ya. Model mengembalikan label string Inggris (`'black'`, ..., `'brown'`, ...), lalu `_nama_label()` menerjemahkannya lewat `NAMA_KELAS` di `utils/info.py` (`'brown' → 'coklat'`, `'grey' → 'abu-abu'`).
7. **Apakah metadata dan model konsisten?**
   * Umumnya konsisten: `classes` (11 kelas, urutan alfabetis), `scaler` (`MinMaxScaler`), `best_parameters`, dan metrik test set (`0.8138` / `0.8132`) cocok 100% dengan rekalkulasi model `.joblib`. Kekurangan kecil: `metadata.json` belum mencantumkan `f1_weighted` (sehingga `utils/info.py:53` mengisinya `"-"`), dan tidak mencatat versi `scikit-learn` (`1.6.1`).
8. **Apakah ada kesalahan / kelemahan implementasi inference lainnya?**
   * **`_confidence()` pada `utils/prediction.py:71–85`:** Karena `SVC` dilatih dengan `probability=False`, fungsi jatuh ke `softmax(model.decision_function(X)[0])`. Pada `SVC` multiclass OVR, nilai `decision_function` berkisar `[-0.5, 10.5]` (kombinasi jumlah suara OVO + margin terkompresi), bukan *log-likelihood*. Menerapkan `exp(skor - max)` pada rentang `0..10.5` menghasilkan angka confidence semu yang **selalu tinggi (~60%–80%)** meski input berada jauh di luar distribusi latih (OOD).
   * **Penanganan `MAX_PIKSEL` dengan `np.random.RandomState(0)`:** Deterministik untuk jumlah piksel sama, tetapi pada mode kamera `160×120 = 19.200` piksel tetap disubsampling ke 8.000.
   * **Konstanta `N_CLUSTER` dan alur warna tampil:** `tampilkan_hasil()` menampilkan `warna[0]` (`C1`) sebagai warna swatch kartu hasil. Apabila nanti model tetap memakai full image (tidak direkomendasikan), swatch-nya akan berwarna putih; jadi solusi yang benar adalah **melatih ulang model pada fitur foreground/objek (tanpa background)** agar selaras dengan ROI di aplikasi!

### 6.3 Kesimpulan Tahap Penyebab Kegagalan Deteksi `brown`

Permasalahan kegagalan deteksi `brown` di aplikasi **bukan disebabkan oleh bug tunggal pada tahap klasifikasi semata**, melainkan terutama oleh **ketidakselarasan ekstraksi citra antara training dan inference (*Training-Serving Skew*)**, yaitu model dilatih pada gambar penuh berlatar putih sementara aplikasi memotong objek menggunakan GrabCut/ROI — lalu diperparah pada tahap **representasi fitur** (9 fitur RGB tanpa HSV/LAB/bobot) dan **kualitas label dataset** (~3–7% sampel `brown` noisy/akromatik/multi-warna).

---

## BAB 7. Rekomendasi Peningkatan Model

Rekomendasi berikut dipilih secara terarah berdasarkan bukti audit aktual (tidak menyarankan semua metode sekaligus).

### A. Penyelarasan Pipeline Training–Inference & Perbaikan ROI (*Prediction Improvement*)

#### Rekomendasi A1: Samakan Ekstraksi Objek (Foreground-Only) di Training dan Inference
1. **Masalah yang diselesaikan:** *Training-Serving Skew* ekstrem yang menjatuhkan Macro F1 dari `81,32%` ke `44,84%` dan Recall `brown` dari `85,25%` ke `14,75%` pada mode unggah.
2. **Alasan teknis:** Model warna seharusnya belajar dari **piksel objek**, bukan bergantung pada 73% background putih studio di Cluster 1. Dengan menerapkan segmentasi foreground yang identik di training dan inference (serta menghapus piksel background putih pada gambar katalog saat training), posisi `C1` selalu konsisten merepresentasikan warna dominan objek baik di dataset, foto unggahan, maupun kamera real-time.
3. **Cara implementasi:** Buat satu fungsi ekstraksi fitur tunggal di `utils/` (dipakai bersama oleh notebook training dan `app.py`). Saat training pada dataset katalog, pisahkan foreground (GrabCut + filter piksel border putih khusus dataset katalog non-`white`, atau GrabCut identik untuk semua kelas termasuk `white` dengan hati-hati agar objek putih tidak terhapus). Simpan kode ekstraksi secara utuh di modul Python agar 100% *reproducible*.
4. **Kelebihan:** Menghilangkan penyebab terbesar kegagalan warna cokelat (dan merah/abu-abu) di aplikasi; membuat model bekerja pada foto nyata maupun kamera tanpa background putih.
5. **Kekurangan:** Membutuhkan ekstraksi ulang fitur `.npy` dan pelatihan ulang model; kelas `white` perlu penanganan khusus agar mask GrabCut tidak menganggap objek putih sebagai background putih.
6. **Prioritas implementasi:** **HIGH (Wajib Pertama)**.
7. **Metrik yang diamati:** Macro F1 dan Recall `brown` pada **evaluasi end-to-end melalui pipeline `app.py`** (Upload GrabCut, Kamera `kotak_tengah`, dan 12 *solid brown swatches*), bukan hanya pada `.npy` mentah.

#### Rekomendasi A2: Kalibrasi Probabilitas & Penyelarasan Versi Library
1. **Masalah yang diselesaikan:** Skor *confidence* palsu (~65–75% pada prediksi salah) dan `InconsistentVersionWarning` (`sklearn 1.6.1` vs `1.9.1`).
2. **Alasan teknis:** Softmax atas `decision_function` OVR SVM bukan probabilitas terkalibrasi. Selain itu, model `.joblib` harus dilatih dan disajikan pada versi `scikit-learn` yang sama.
3. **Cara implementasi:** Latih `SVC(..., probability=True, random_state=42)` atau bungkus model akhir dengan `CalibratedClassifierCV(method='sigmoid', cv=5)`, dan kunci versi paket di `requirements.txt` (`scikit-learn==...`, `numpy==...`, `joblib==...`).
4. **Kelebihan:** Skor keyakinan menjadi jujur secara probabilistik (dapat mendeteksi prediksi ragu-ragu); menghilangkan risiko error serialisasi.
5. **Kekurangan:** Sedikit menambah waktu training (internal 5-fold Platt scaling).
6. **Prioritas implementasi:** **MEDIUM**.
7. **Metrik yang diamati:** *Expected Calibration Error (ECE)* / *Brier score* / *Log-loss* pada test set, serta tidak munculnya `InconsistentVersionWarning`.

---

### B. Rekayasa Fitur Warna (*Feature Engineering*)

#### Rekomendasi B1: Fitur Multi-Ruang Warna (RGB + HSV + CIE LAB) + Bobot Cluster + Statistik Distribusi
1. **Masalah yang diselesaikan:** Batas performa Macro F1 ~81% (*representational bottleneck*) dan tumpang tindih `brown` dengan `black`/`grey`/`orange`/`red` serta `purple` dengan `blue`.
2. **Alasan teknis:**
   * **HSV** memisahkan *Hue* (gunakan representasi siklik $\sin(H), \cos(H)$ agar merah di $0°/360°$ tidak terputus!), *Saturation* (memisahkan `brown` dari `black`/`grey`), dan *Value* (memisahkan `brown` dari `orange`/`pink`).
   * **CIE LAB** (`L*, a*, b*`) bersifat *perceptually uniform*, sehingga jarak antar warna sesuai persepsi mata manusia.
   * **Proporsi cluster (`w1, w2, w3`)** dan **statistik distribusi (mean, std, median/IQR per kanal HSV & LAB, plus histogram Hue-Saturation kasar)** menangkap keragaman warna objek tanpa kehilangan informasi ketika objek memiliki sedikit aksen/bayangan.
3. **Cara implementasi:** Dari piksel foreground ROI: (a) jalankan K-Means `k=3` pada ruang LAB atau RGB → ambil 3 centroid dalam RGB, HSV ($\sin H, \cos H, S, V$), dan LAB beserta 3 bobot proporsinya; (b) tambahkan mean, median, dan std dari `L*, a*, b*, S, V` serta histogram Hue (misal 12 bin) pada piksel ber-saturasi (`S > 25`). Total sekitar 35–50 fitur numerik ringan yang tetap sangat cepat untuk kamera real-time.
4. **Kelebihan:** Langsung memberi sinyal eksplisit yang dibutuhkan untuk membedakan cokelat gelap, cokelat hangat, hitam, abu-abu, oranye, dan merah; sangat meningkatkan daya pisah model klasik.
5. **Kekurangan:** Dimensi fitur meningkat (dari 9 ke ~40), sehingga wajib memakai `StandardScaler` di dalam `Pipeline` dan *hyperparameter tuning* ulang.
6. **Prioritas implementasi:** **HIGH**.
7. **Metrik yang diamati:** Peningkatan Macro F1 (target >86%–90%), kenaikan F1 khusus pada kelas terlemah (`brown`, `grey`, `purple`, `orange`, `white`), serta penurunan proporsi *support vectors* (<30%).

---

### C. Perbaikan Dataset (*Dataset Improvement*)

#### Rekomendasi C1: Audit & Pembersihan *Labeling Noise* + Sinkronisasi Folder `dataset/`
1. **Masalah yang diselesaikan:** Kesalahan label aktual (sepatu/ikat pinggang hitam pekat & kacamata oranye di folder `brown`; produk multi-warna ambigu) dan 3 file duplikat tersisa di disk lokal.
2. **Alasan teknis:** Label yang salah di data latih memaksa SVM membentuk batas keputusan yang melengkung/berisik (*high support vector count*), sedangkan label salah di data uji menurunkan batas atas akurasi yang dapat dicapai model sebaik apa pun.
3. **Cara implementasi:** Hapus 3 duplikat lokal agar `dataset/` sinkron dengan CSV. Lakukan audit berbasis *confident learning* (menggunakan prediksi *out-of-fold* `cross_val_predict` + filter outlier `S < 20` pada kelas berwarna seperti `brown`, `orange`, `red`) untuk meninjau ulang dan memperbaiki/menghapus sampel yang salah label atau terlalu multi-warna. Juga tangani 188 PNG mode `P` transparan secara konsisten (komposit ke latar netral atau langsung ambil piksel alpha > 0 sebagai foreground!).
4. **Kelebihan:** Mengurangi noise batas keputusan secara permanen tanpa menambah kompleksitas model; menaikkan Precision & Recall `brown` secara nyata.
5. **Kekurangan:** Membutuhkan verifikasi visual manual agar tidak salah membuang sampel valid yang sulit.
6. **Prioritas implementasi:** **MEDIUM**.
7. **Metrik yang diamati:** Penurunan FN & FP pada kelas `brown`, `black`, `grey`, `orange`; penurunan jumlah *support vectors*.

#### Rekomendasi C2: Penambahan Sampel Non-Studio & Augmentasi Pencahayaan Terbatas
1. **Masalah yang diselesaikan:** Kesenjangan domain (*domain gap*) antara foto studio katalog e-commerce yang terang dengan foto kamera pengguna di ruangan redup/beragam.
2. **Alasan teknis:** Warna cokelat sangat sensitif terhadap perubahan pencahayaan (*exposure* & *white balance*). Dataset saat ini 100% berasal dari katalog studio.
3. **Cara implementasi:** Kumpulkan sampel tambahan foto nyata (kamera ponsel/webcam di pencahayaan terang, sedang, dan redup) khususnya untuk kelas sensitif (`brown`, `black`, `grey`, `purple`, `orange`), dan/atau terapkan augmentasi kecerahan/kontras ringan (`±15%` pada data latih saja, jangan berlebihan agar `orange` tidak berubah menjadi `brown` atau `brown` menjadi `black`).
4. **Kelebihan:** Meningkatkan ketangguhan model pada kondisi penggunaan nyata di aplikasi Streamlit.
5. **Kekurangan:** Augmentasi pencahayaan yang terlalu agresif berisiko merusak makna label warna (misalnya oranye digelapkan menjadi cokelat namun tetap berlabel oranye).
6. **Prioritas implementasi:** **MEDIUM–LOW** (dilakukan setelah pipeline ROI dan fitur diperbaiki).
7. **Metrik yang diamati:** Akurasi & Recall per kelas pada *hold-out test set* foto kamera nyata (di luar dataset katalog).

---

### D. Optimasi Model (*Model Optimization*)

#### Rekomendasi D1: Perluasan Tuning SVM (Kernel RBF + Poly, `C` Lebih Luas, 5-Fold CV) & Pembanding Model
1. **Masalah yang diselesaikan:** Ruang tuning sebelumnya terlalu sempit (`poly` saja, `C ≤ 10`, 3-fold CV) sehingga potensi optimal SVM (khususnya kernel `rbf`) belum tergali.
2. **Alasan teknis:** Pada fitur warna multi-ruang (RGB+HSV+LAB+histogram ~40 dimensi), kernel **`rbf`** dengan `C ∈ [0.1, 1, 10, 50, 100]` dan `gamma ∈ ['scale', 0.01, 0.05, 0.1]` sering memberikan batas keputusan lokal yang jauh lebih halus dan stabil dibanding polinomial derajat 3. Pembandingan dengan **Random Forest / ExtraTrees / Gradient Boosting (HistGradientBoosting atau LightGBM)** juga diperlukan sebagai *benchmark* objektif pada fitur baru.
3. **Cara implementasi:** Gunakan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` dengan `Pipeline([('scaler', StandardScaler()), ('clf', ...)])`, uji `class_weight=[None, 'balanced']`, dan laporkan mean ± std skor CV 5-fold sebelum evaluasi tunggal pada test set.
4. **Kelebihan:** Memastikan konfigurasi model optimal secara sistematis dengan estimasi varians yang valid.
5. **Kekurangan:** Waktu komputasi tuning lebih lama dibanding 3-fold grid kecil.
6. **Prioritas implementasi:** **MEDIUM** (dijalankan setelah fitur dan pipeline ROI baru siap).
7. **Metrik yang diamati:** Mean ± Std 5-Fold CV Macro F1, Validation Macro F1, Test Macro F1, dan Recall minimum antar kelas (*worst-class F1*).

---

## BAB 8. Prioritas Perbaikan dan Rencana Eksperimen

### 8.1 Tabel Prioritas Perbaikan

| Prioritas | Permasalahan | Solusi | Alasan | Tingkat Kesulitan |
|---|---|---|---|---|
| **HIGH** | **Training-Serving Skew ekstrem:** model dilatih pada full image (~73% BG putih → C1=putih), sedangkan `app.py` memakai GrabCut/`kotak_tengah` (C1=objek), membuat Recall `brown` anjlok ke 14,75% (0/12 pada swatch murni). | Satukan fungsi ekstraksi foreground/ROI yang **identik** antara training dan inference (ekstraksi piksel objek tanpa background putih, gunakan 1 modul bersama di `utils/`). | Penyebab #1 kegagalan deteksi `brown` (dan `grey`/`red`) di aplikasi; memberi dampak perbaikan terbesar secara langsung. | Sedang |
| **HIGH** | **Representasi fitur terlalu lemah:** hanya 9 fitur centroid RGB mentah tanpa HSV/LAB, tanpa bobot proporsi cluster, dan tanpa statistik/histogram sebaran warna. | Bangun *feature extractor* baru berbasis piksel foreground: gabungan RGB + HSV ($\sin H, \cos H, S, V$) + CIE LAB + bobot cluster + mean/std & histogram Hue-Saturation. | Secara teknis memecah tumpang tindih `brown` vs `black`/`grey`/`orange`/`red` dan menaikkan batas atas Macro F1 di atas 81%. | Sedang |
| **HIGH** | **Reproduktibilitas rusak:** Cell 5 notebook `02_Preprocessing_Feature_Extraction.ipynb` kosong dan `utils/preprocessing.py` tidak dipakai (*dead code*). | Pindahkan seluruh logika preprocessing & ekstraksi fitur ke modul Python bersih di `utils/` yang diimpor langsung oleh notebook training dan `app.py`. | Menjamin konsistensi 100% antara eksperimen, pelatihan, dan produksi serta mencegah skew terulang. | Rendah |
| **MEDIUM** | **Tuning SVM belum optimal:** hanya kernel `poly`, `C` mentok di 10, 3-fold CV, tanpa tuning `rbf`, tanpa `class_weight`, tanpa `random_state` di GridSearch. | Lakukan 5-Fold `StratifiedKFold` tuning untuk SVM (`rbf` & `poly`, `C` hingga 100, `gamma`, `class_weight`) serta bandingkan dengan HistGradientBoosting / Random Forest pada fitur baru. | Memaksimalkan potensi fitur baru secara terukur dan mengurangi bias pemilihan model. | Sedang |
| **MEDIUM** | ***Confidence score* menyesatkan & versi sklearn tidak cocok:** softmax atas `decision_function` OVR memberi skor ~70% palsu; model `1.6.1` dimuat di `1.9.1`. | Aktifkan kalibrasi probabilitas (`probability=True` / `CalibratedClassifierCV`) dan pin versi dependensi di `requirements.txt` sesuai lingkungan training. | Menjamin keandalan metrik keyakinan bagi pengguna dan mencegah error kompatibilitas saat deployment. | Rendah |
| **MEDIUM** | **Labeling noise, 188 PNG transparan, & 3 duplikat lokal:** ditemukan gambar hitam/oranye berlabel `brown`, produk multi-warna, dan 3 file duplikat tersisa di `dataset/`. | Sinkronkan `dataset/` lokal, tangani channel alpha PNG secara konsisten, dan lakukan pembersihan/re-labeling sampel noisy berbasis *out-of-fold error inspection*. | Mengurangi noise pada batas keputusan SVM serta membersihkan evaluasi kelas `brown`, `black`, `grey`, `orange`. | Sedang |
| **LOW** | **Domain gap foto studio vs kamera nyata:** seluruh dataset berupa katalog e-commerce terang, belum mencakup kondisi kamera ruangan/cahaya redup. | Kumpulkan mini benchmark foto kamera nyata (11 warna × 10–20 foto) dan tambahkan sampel/augmentasi pencahayaan ringan terkontrol pada data latih. | Meningkatkan ketahanan deteksi pada kondisi penggunaan langsung via webcam/ponsel. | Tinggi |
| **LOW** | **Kelengkapan metadata & UI:** `metadata.json` belum menyimpan `f1_weighted`, versi sklearn, dan rincian metrik per kelas. | Lengkapi skema `metadata.json` secara otomatis saat penyimpanan model. | Meningkatkan transparansi dokumentasi sistem di halaman informasi aplikasi. | Rendah |

### 8.2 Rencana Eksperimen Terkontrol (*Controlled Ablation Plan*)

Setiap eksperimen harus mengubah **hanya satu variabel utama** pada satu waktu, menggunakan split data yang sama (`train_files.csv`, `validation_files.csv`, `test_files.csv`), dan dievaluasi pada **dua tolok ukur wajib**: (1) **Validation/Test Set End-to-End** (lewat fungsi inference aplikasi), dan (2) **Sanity Check 12 Swatch Cokelat Murni + Mini Benchmark Foto Kamera Nyata**.

| Tahap | Eksperimen | Perubahan Terkontrol | Metrik Kunci yang Dicatat | Kriteria Lolos ke Tahap Berikutnya |
|---|---|---|---|---|
| **Exp 0 (Baseline)** | Audit baseline saat ini *(sudah diukur)* | Tidak ada perubahan | Macro F1 Val/Test (`81,3%`), End-to-End GrabCut Macro F1 (`44,8%`), Brown GrabCut Recall (`14,8%`), Swatch Brown (`0/12`). | Titik acuan pembanding. |
| **Exp 1 (Pipeline Alignment)** | Penyelarasan Foreground/ROI | Tetap 9 fitur RGB K-Means + SVM sama, tetapi **ekstraksi training memakai ROI/foreground yang identik** dengan `app.py` (dengan penanganan khusus kelas `white` agar tidak terhapus). | End-to-End GrabCut Macro F1, Brown Recall (GrabCut & Kamera), Swatch Brown (`?/12`). | Gap antara evaluasi `.npy` dan `app.py` turun hingga `<2%`; Swatch Brown naik signifikan (target ≥8/12). |
| **Exp 2 (Feature Engineering)** | Penambahan HSV + CIE LAB + Bobot + Statistik/Histogram | Pipeline ROI dari Exp 1 + SVM sama; hanya mengganti ekstraktor fitur (dari 9 RGB ke fitur multi-ruang warna + bobot + statistik). | 5-Fold CV Macro F1 (mean ± std), Val Macro F1, Per-class F1 (`brown`, `grey`, `purple`, `orange`), % Support Vectors. | CV & Val Macro F1 naik signifikan (target +4% s.d. +8% dari Exp 1) dan F1 `brown` meningkat. |
| **Exp 3 (Model Tuning & Benchmark)** | Tuning SVM (`rbf`, `poly`, `C`, `gamma`, `class_weight`) + Kalibrasi vs RF/HistGB | Fitur terbaik dari Exp 2; bandingkan model dengan 5-Fold CV dan kalibrasi probabilitas. | CV Macro F1, Val Macro F1, Worst-class F1, Log-loss/ECE, Latensi inferensi per frame (harus `<100 ms` untuk kamera). | Pilih model dengan keseimbangan terbaik antara Macro F1, Worst-class F1, kalibrasi, dan kecepatan kamera. |
| **Exp 4 (Data Cleaning)** | Pembersihan *label noise* & konsistensi PNG transparan | Model & fitur terbaik dari Exp 3; perbaiki/bersihkan sampel salah label yang terverifikasi secara visual (catat daftar perubahan secara transparan). | Perubahan CV Macro F1, Precision & Recall `brown`, serta evaluasi pada subset uji bersih & asli. | Tidak menurunkan generalisasi, mengurangi false positive/negative antar kelas berdekatan. |
| **Exp 5 (Real-World Validation)** | Uji foto nyata & augmentasi pencahayaan ringan | Uji model Exp 4 pada mini benchmark foto kamera nyata; jika masih sensitif cahaya redup, uji penambahan data/augmentasi ringan ±15% pada data latih. | Akurasi & Macro F1 pada **Test Set final** (hanya dijalankan sekali di akhir) + skor pada benchmark foto nyata. | Siap diproduksi jika performa konsisten di test set katalog, swatch murni, dan foto kamera nyata. |

---

## BAB 9. Kesimpulan

Berikut jawaban objektif berbasis bukti aktual atas seluruh pertanyaan utama audit:

1. **Mengapa performa model saat ini berada di sekitar F1-score 81%?**
   Karena model mengalami **batas kapasitas representasi fitur (*representational bottleneck*)** — bukan *severe overfitting* (gap Train 86,09% vs Test 81,32% hanya 4,77%). Penyebab utamanya adalah: (a) 3 dari 9 fitur terbuang untuk background putih (79% sampel latih punya `C1 = putih`), (b) hanya menggunakan 3 centroid RGB mentah tanpa HSV/LAB, tanpa bobot proporsi cluster, dan tanpa histogram/varians warna, (c) adanya *labeling noise* dan produk multi-warna di dataset, serta (d) ruang tuning SVM yang terbatas hanya pada kernel `poly` dengan `C ≤ 10`.
2. **Mengapa warna cokelat sulit dideteksi?**
   Ada dua lapisan penyebab yang terbukti:
   * **Penyebab Utama di Aplikasi (*Training-Serving Skew*):** Sebanyak **95,5%** sampel latih `brown` memiliki `C1 = putih background` (tertinggi dari 11 kelas, dengan median 75,6% piksel putih), sehingga SVM belajar bahwa `brown` **harus** memiliki `C1 ≈ putih` dan warna cokelat di `C2`. Ketika aplikasi (`app.py`) memotong objek memakai GrabCut atau `kotak_tengah` — atau pengguna memotret objek cokelat pekat memenuhi frame — `C1` berubah menjadi warna cokelat objek. Akibatnya Recall `brown` anjlok dari **85,25% → 14,75%** (Upload GrabCut) dan **0/12 (0%)** pada warna cokelat pekat murni (mayoritas diprediksi sebagai `hitam`, `oranye`, atau `pink`).
   * **Penyebab Sekunder di Fitur & Dataset:** Di ruang RGB tanpa HSV/LAB, cokelat gelap sangat dekat dengan `black` dan `grey`, sementara cokelat hangat dekat dengan `orange`/`red`; ditambah ~3–7% sampel `brown` yang akromatik/salah label.
3. **Apa penyebab utama kesalahan prediksi?**
   * **Pada penggunaan aplikasi nyata:** **Training-Serving Skew** (background putih di training vs GrabCut/ROI di inference), yang menurunkan Macro F1 secara keseluruhan dari **81,32% → 44,84%** pada mode unggah dan **56,25%** pada mode kamera.
   * **Pada evaluasi dataset asli (`X_test.npy`):** Kemiripan RGB antar kelas berdekatan (`purple↔blue`, `orange↔pink`, `grey↔white`, `brown↔black/grey`), hilangnya 1/3 kapasitas fitur akibat background putih, dan produk multi-warna/label noisy.
4. **Apakah masalah berasal dari dataset, preprocessing, feature extraction, SVM, atau prediction pipeline?**
   Masalah terbesar adalah **ketidakselarasan antara tahap Preprocessing/Feature Extraction (saat training) dengan Prediction/ROI Pipeline (saat inference)**, diikuti oleh **kelemahan Feature Extraction** (hanya 9 fitur RGB) dan **kualitas pelabelan/domain dataset** (100% katalog berlatar putih + noise label). Dataset **tidak** bermasalah pada keseimbangan kelas, dan algoritma SVM sendiri bukan sumber kegagalan utama (hanya belum di-tuning optimal pada fitur yang bersih).
5. **Apakah ada implementasi kode yang kurang tepat?**
   Ya, ditemukan beberapa kelemahan implementasi aktual:
   * `app.py` + `utils/roi.py` menerapkan GrabCut/`kotak_tengah` yang **tidak pernah diterapkan saat training**.
   * `notebooks/02_Preprocessing_Feature_Extraction.ipynb` **Cell 5 kosong**, merusak reproduktibilitas ekstraksi `.npy`.
   * `utils/preprocessing.py` adalah **dead code** yang tidak pernah dipakai.
   * `utils/prediction.py` menghitung `_confidence()` memakai softmax atas `decision_function` OVR yang tidak terkalibrasi (memberikan tingkat keyakinan tinggi semu ~65–75% pada prediksi yang salah).
   * `models/svm_color_model.joblib` disimpan dengan `scikit-learn 1.6.1`, dimuat di `1.9.1` (`InconsistentVersionWarning`), sementara `requirements.txt` tidak mematok versi.
   * `dataset/` lokal masih menyimpan 3 file duplikat yang sudah dibuang dari CSV.
6. **Apa saja yang harus diperbaiki terlebih dahulu?**
   1. Menyamakan pipeline ekstraksi foreground/ROI antara training dan inference melalui satu modul `utils/` bersama (**Exp 1**).
   2. Mengganti 9 fitur RGB mentah dengan fitur multi-ruang warna (RGB + HSV siklik + CIE LAB + bobot cluster + statistik/histogram) pada piksel foreground (**Exp 2**).
   3. Melakukan 5-fold tuning SVM (`rbf` & `poly`) + kalibrasi probabilitas + mengunci versi library (**Exp 3**).
7. **Metode apa yang paling berpotensi meningkatkan performa model?**
   Kombinasi **(1) pelatihan ulang berbasis piksel foreground (menghilangkan bias background putih)** + **(2) fitur HSV siklik ($\sin H, \cos H, S, V$) dan CIE LAB (`L*, a*, b*`) lengkap dengan bobot proporsi cluster dan statistik distribusi** + **(3) SVM kernel RBF/Poly ter-tuning dengan probabilitas terkalibrasi**.
8. **Bagaimana cara menguji apakah perbaikan tersebut berhasil?**
   Melalui evaluasi terkontrol bertahap (*ablation*) dengan 4 indikator wajib yang diukur bersama:
   * **5-Fold CV & Validation Macro F1 (mean ± std)** serta **F1 per kelas** (khususnya `brown`, `grey`, `purple`, `orange`).
   * **Evaluasi End-to-End melalui fungsi `app.py` (Upload GrabCut & Kamera `kotak_tengah`)** — memastikan selisih performa antara evaluasi offline dan aplikasi `<2%`.
   * **Uji *Sanity Check* 12 Swatch Cokelat Murni** (naik dari `0/12` menuju `≥10/12` tanpa perlu background putih).
   * **Mini Benchmark Foto Nyata** (diambil dari kamera/ponsel dalam beberapa kondisi pencahayaan) dan pengecekan kalibrasi *confidence score* (Log-loss/ECE) sebelum evaluasi akhir tunggal pada `test_files.csv`.

---

### Lampiran Visualisasi Pendukung Audit

Seluruh grafik dan bukti visual audit disimpan secara terpisah (tanpa mengubah artefak asli proyek) di folder `audit_visualisasi/`:
1. `audit_visualisasi/01_false_negative_brown_test.png` — 9 sampel False Negative kelas `brown` pada Test Set beserta fitur C1/C2.
2. `audit_visualisasi/02_bukti_visual_grabcut_skew_brown.png` — Bukti visual 6 gambar `brown` yang benar di Full Image tetapi gagal setelah GrabCut ROI di `app.py`.
3. `audit_visualisasi/03_grafik_dampak_training_serving_skew.png` — Grafik perbandingan Macro F1, F1 Brown, dan Recall Brown di 4 pipeline (Training vs Full Image vs Kamera vs Upload GrabCut).
4. `audit_visualisasi/04_dominasi_background_putih_cluster1.png` — Persentase sampel `X_train` dengan Cluster 1 berupa background putih (`RGB ≥ 235`) per kelas.
5. `audit_visualisasi/05_confusion_matrix_svm_test.png` — Heatmap Confusion Matrix 11×11 Model SVM pada Test Set (N = 682).
