# Klasifikasi Daun Mangga & Nangka — Transfer Learning Xception + Flask

Aplikasi web untuk mengklasifikasikan gambar daun **Mangga (Mango)** dan
**Nangka (Jackfruit)** menggunakan Transfer Learning dengan arsitektur
**Xception**, disajikan lewat antarmuka web **Flask + Bootstrap 5**.

## 1. Struktur Folder

```
project_mango_jackfruit/
├── dataset/
│   └── train/
│       ├── mango/          <- taruh 50 gambar daun mangga di sini
│       └── jackfruit/      <- taruh 50 gambar daun nangka di sini
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── uploads/            <- otomatis dibuat untuk menyimpan hasil upload
├── train_model.py
├── app.py
├── requirements.txt
└── model_xception_mango_jackfruit.h5   <- dihasilkan setelah training
```

## 2. Menyiapkan Dataset

1. Download dataset dari Kaggle:
   https://www.kaggle.com/datasets/gehanliyanage/sri-lanka-mango-and-jackfruits-leaf/data
2. Ekstrak, lalu pisahkan gambar ke dalam folder:
   - `dataset/train/mango/` (gambar daun mangga)
   - `dataset/train/jackfruit/` (gambar daun nangka)
3. Pastikan format gambar `.jpg`/`.jpeg`/`.png`.

> Catatan: `train_model.py` sudah menggunakan `validation_split=0.2` pada
> `ImageDataGenerator`, jadi Anda **tidak perlu** membuat folder `val/`
> terpisah — pembagian 80% train / 20% validation dilakukan otomatis
> dari isi folder `dataset/train/`.

## 3. Instalasi Environment

Disarankan menggunakan virtual environment (Python 3.10/3.11):

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Melatih Model (Training)

```bash
python train_model.py
```

Proses ini akan:
- Melatih model Xception (base model dibekukan/frozen, hanya head baru yang dilatih)
- Menggunakan augmentasi agresif (rotasi, zoom, flip, shift, shear, brightness)
  karena dataset kecil (100 gambar)
- Menghitung `class_weight` otomatis untuk mengantisipasi imbalance
- Menyimpan model terbaik ke `model_xception_mango_jackfruit.h5`
- Menyimpan mapping label ke `class_indices.json`
- Menampilkan & menyimpan grafik accuracy/loss ke `training_history.png`

Karena dataset sangat kecil, `EarlyStopping` akan menghentikan training
lebih awal jika `val_accuracy` sudah stabil (maks. 20 epoch).

## 5. Menjalankan Aplikasi Web

Pastikan file `model_xception_mango_jackfruit.h5` dan `class_indices.json`
sudah ada (hasil dari langkah training), lalu jalankan:

```bash
python app.py
```

Buka browser ke: **http://127.0.0.1:5000**

- Upload gambar daun (mangga/nangka) lewat halaman utama.
- Klik **"Prediksi Sekarang"**.
- Hasil klasifikasi (label + confidence score) akan tampil di halaman yang sama.

## 6. Tips Jika Ingin Meningkatkan Akurasi

- Tambah jumlah data (data augmentation offline, atau cari data tambahan).
- Coba fine-tuning: unfreeze beberapa layer terakhir Xception
  (`base_model.trainable = True` untuk sebagian layer) dengan learning
  rate yang sangat kecil (misal `1e-5`), lalu lanjutkan training beberapa
  epoch lagi.
- Gunakan `k-fold cross validation` karena dataset kecil, supaya evaluasi
  lebih stabil dan tidak terlalu bergantung pada satu split data saja.

## 7. Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: tensorflow` | Jalankan `pip install -r requirements.txt` |
| Model gagal load di `app.py` | Pastikan sudah menjalankan `train_model.py` terlebih dahulu |
| Prediksi selalu 1 kelas saja | Cek kembali jumlah gambar di tiap folder, dan pastikan tidak ada file rusak/corrupt |
| Error CUDA/GPU | Training tetap bisa jalan di CPU, hanya lebih lambat |
# klasifikasi-daun-mangga-dan-nangka
