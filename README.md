# 💻 Laptop Price Prediction — End-to-End Regression Project

Prediksi harga jual laptop menggunakan regresi, dibangun dengan pipeline preprocessing terstruktur, feature engineering dari kolom teks komposit, dan perbandingan model berbasis linear vs ensemble vs boosting.

Dataset: [Kaggle — Laptop Price Dataset](https://www.kaggle.com/datasets/muhammetvarl/laptop-price)

---

## 📌 Problem Statement

Retailer, e-commerce, dan pabrikan laptop membutuhkan cara sistematis untuk menilai kewajaran harga sebuah laptop berdasarkan spesifikasi teknisnya — bukan sekadar intuisi atau perbandingan manual satu per satu. Tanpa alat bantu yang objektif, sulit mengidentifikasi laptop yang **undervalued** (harga terlalu murah dibanding spesifikasi) atau **overvalued** (harga terlalu mahal), padahal keduanya sama-sama berisiko terhadap margin dan daya saing harga.

**Goal:** membangun model regresi yang memprediksi `Price_euros` berdasarkan spesifikasi laptop (RAM, CPU, GPU, penyimpanan, jenis layar, berat, dll).

## 📊 Hasil Akhir

| Metric | Nilai |
|---|---|
| Model terbaik | **XGBoost Regressor** |
| R² Score | **0.86** |
| MAE (Mean Absolute Error) | **€192** |

Model berbasis boosting (XGBoost) mengungguli model linear (Linear Regression, R²=0.81) maupun ensemble sederhana (Random Forest, R²=0.85) — mengindikasikan hubungan antara spesifikasi dan harga laptop bersifat **non-linear**, sehingga algoritma yang mampu menangkap interaksi antar-fitur secara kompleks memberikan hasil yang lebih akurat.

Fitur paling berpengaruh terhadap harga: **kapasitas RAM** (`Ram_GB`), **kategori CPU** (`Cpu_Brand`, khususnya segmentasi Intel Core i7 vs Other Intel Processor), dan **tipe perangkat** (`TypeName_Notebook`).

## 🧠 Metodologi

Pipeline dibangun mengikuti siklus data science standar industri:

1. **Business Understanding** — definisi masalah harga laptop, target (`Price_euros`), dan skenario dampak bisnis untuk tiga pemangku kepentingan (retailer, pabrikan, procurement B2B)
2. **Data Understanding** — penelaahan struktur data (1.303 baris, 13 kolom awal), identifikasi tipe data, statistik deskriptif, dan korelasi awal
3. **Data Validation** — pengecekan duplikat (0 ditemukan), missing value (0 ditemukan), dan deteksi outlier harga menggunakan metode IQR (29 baris di atas batas atas)
4. **Data Cleaning** — drop kolom identifier (`laptop_ID`), standardisasi tipe data (`Ram`, `Weight` dari teks ke numerik)
5. **Feature Engineering** — ekstraksi fitur baru dari kolom teks komposit: `Touchscreen`, `IPS_Panel` (dari `ScreenResolution`), `Cpu_Brand` & `Gpu_Brand` (disederhanakan dari `Cpu`/`Gpu`), `SSD` & `HDD` (dipisah dari `Memory`)
6. **EDA Lanjutan** — analisis univariat (distribusi harga, log transformation) dan multivariat (RAM × CPU × harga)
7. **Preprocessing** — log transformation pada target, one-hot encoding untuk fitur kategorikal, train-test split 80:20
8. **Model Comparison** — 3 algoritma (Linear Regression sebagai baseline, Random Forest, XGBoost) dibandingkan dengan metric konsisten (R² dan MAE)
9. **Evaluation & Interpretation** — evaluasi di data uji yang belum pernah dilihat model, dilanjutkan analisis feature importance untuk memastikan model dapat dijelaskan (*explainable*)
10. **Business Recommendation** — menerjemahkan hasil model jadi rekomendasi konkret: dynamic pricing (retailer), feature ROI untuk R&D (pabrikan), dan efisiensi negosiasi (procurement B2B)

### 🔍 Kenapa outlier tidak langsung dibuang?

29 baris data dengan harga di atas batas atas IQR (>€2.821) awalnya terdeteksi sebagai outlier statistik. Namun sebelum diputuskan, dilakukan **validasi domain**: baris-baris ini rata-rata memiliki RAM 22,3 GB (jauh di atas rata-rata umum) dan didominasi kategori laptop Gaming — menunjukkan bahwa ini adalah laptop premium yang valid secara bisnis, bukan kesalahan input. Outlier ini dipertahankan agar model tetap mampu mengenali segmen high-end, bukan hanya laptop kelas entry-mid.

## 📁 Struktur Project

```
laptop-price-prediction/
├── data/
│   └── laptop_price.csv
├── Laptop_Price_Prediction.ipynb   # Notebook utama (cleaning → feature engineering → modeling → evaluasi)
├── requirements.txt
└── README.md
```

## ⚙️ Cara Menjalankan Project

Project ini disusun dalam format Jupyter Notebook dan dapat dijalankan dengan sangat mudah tanpa perlu melakukan instalasi *library* atau *environment* di komputer lokal. Kamu bisa mengeksekusinya secara langsung menggunakan **Google Colab**. Berikut adalah langkah-langkahnya:

**1. Unduh File Notebook (.ipynb)**
* Buka repositori GitHub project ini.
* Cari dan klik file utama notebook, yaitu `Laptop_Price_Prediction.ipynb` (atau sesuaikan dengan nama file finalmu).
* Klik tombol **Download raw file** (ikon panah ke bawah di sudut kanan atas area kode) untuk mengunduh dan menyimpan file tersebut ke perangkatmu.

**2. Buka di Google Colab**
* Buka browser dan akses [Google Colab](https://colab.research.google.com/).
* Pastikan kamu sudah masuk (login) menggunakan akun Google.
* Pada jendela *pop-up* yang muncul, pilih tab **Upload** (Unggah).
* Klik **Browse** dan pilih file `.ipynb` yang baru saja kamu unduh pada Langkah 1.

**3. Jalankan File di Colab (Run)**
* Setelah notebook terbuka, hubungkan ke server Google dengan mengklik tombol **Connect** (Hubungkan) di sudut kanan atas layar.
* Untuk mengeksekusi seluruh *pipeline* data *science* dari awal hingga akhir secara otomatis, klik menu **Runtime** di bilah navigasi atas, lalu pilih **Run all** (Jalankan semua).
* **Alternatif:** Jika kamu ingin membaca dan memahami prosesnya secara bertahap, kamu bisa menjalankan kode blok per blok (per *cell*) dengan mengklik ikon **Play** di sebelah kiri setiap *cell* atau menekan tombol `Shift + Enter` pada *keyboard*.

## ⚠️ Limitations

- **Cakupan pasar terbatas**: dataset berasal dari snapshot pasar laptop tertentu (harga dalam Euro) — model tidak otomatis generalizable ke pasar, mata uang, atau periode waktu lain tanpa kalibrasi ulang.
- **Sensitivitas terhadap segmen premium**: karena outlier harga tinggi sengaja dipertahankan, model perlu dievaluasi ulang secara berkala seiring masuknya varian laptop baru dengan spesifikasi ekstrem yang belum terwakili di data training.
- Belum ada prediction interval — untuk use case pricing strategis, estimasi rentang harga (bukan titik tunggal) akan lebih informatif dibanding satu angka prediksi.

## 🚀 Next Steps

- Hyperparameter tuning sistematis menggunakan `GridSearchCV`/`RandomizedSearchCV` pada model XGBoost
- Menambahkan algoritma pembanding lain (LightGBM, CatBoost) untuk data dengan banyak fitur kategorikal
- Deploy sebagai REST API sederhana (FastAPI) untuk estimasi harga real-time
- Membangun fitur "Cek Harga Trade-in" berbasis model untuk use case retailer

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `matplotlib` · `seaborn`

---

**Author:** Efraim Imanuel Parasak
