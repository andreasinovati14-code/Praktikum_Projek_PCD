# Pipeline Deep Learning Terintegrasi untuk Restorasi Citra Kualitas Rendah dan Segmentasi Semantik pada Data Terbatas

**Nama folder:** `Project-DL-Restorasi-Segmentasi`  
**Bahasa:** Python  
**Lingkungan yang disarankan:** Google Colab untuk pelatihan; VS Code untuk pengembangan dan pengelolaan kode.

[![Buka di Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasinovati14-code/Praktikum_Projek_PCD/blob/main/notebooks/Colab_Training.ipynb)

## 1. Tujuan

Project ini membangun dan mengevaluasi pipeline dua tahap:

1. **Restorasi citra:** citra bersih diberi degradasi Gaussian noise sintetis, lalu dipulihkan dengan DnCNN. Bilateral Filter dan Median Filter disediakan sebagai pembanding klasik.
2. **Segmentasi semantik:** citra dipetakan ke kelas pada tingkat piksel dengan U-Net dan DeepLabV3-MobileNetV3. Model segmentasi dilatih pada citra bersih; evaluasi kemudian membandingkan citra bersih, citra ter-noise, dan citra hasil restorasi.

Project juga menyediakan analisis fitur tambahan menggunakan GLCM (tekstur) dan Hu Moments (bentuk), serta metrik PSNR, SSIM, Pixel Accuracy, mIoU, Dice, dan waktu komputasi.

> **Catatan metodologis:** tahap awal menggunakan degradasi Gaussian noise sintetis dari citra CamVid. Karena itu, hasil awal mengukur ketahanan terhadap noise sintetis, bukan seluruh jenis kerusakan dunia nyata seperti motion blur, defocus blur, atau kompresi JPEG. Jenis degradasi lain dapat ditambahkan sebagai eksperimen lanjutan.

## 2. Dataset awal: CamVid

Project ini memakai **CamVid** sebagai dataset awal karena berisi citra pemandangan jalan dan mask segmentasi semantik berwarna. Varian yang umum digunakan memiliki sekitar 701 pasangan citra-mask dan 32 label semantik; pembagian train/validation/test dapat sedikit berbeda antar-distribusi.

Sumber informasi dan unduhan:

- [CamVid dataset – University of Waikato](https://datasets.cms.waikato.ac.nz/ufdl/camvid/)
- [Ringkasan struktur CamVid dan class_dict.csv](https://www.cril.univ-artois.fr/pyimagelabeling/datasets/camvid/)

Periksa ketentuan lisensi dan atribusi dari sumber dataset sebelum menggunakannya untuk publikasi atau distribusi ulang.

### Struktur dataset yang didukung

Letakkan dataset di `dataset/CamVid/`. Loader mendukung dua susunan folder berikut.

**Susunan A (direkomendasikan):**

```text
dataset/CamVid/
├── class_dict.csv
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── masks/
    ├── train/
    ├── val/
    └── test/
```

**Susunan B (susunan yang umum ditemukan pada paket CamVid):**

```text
dataset/CamVid/
├── class_dict.csv
├── train/
├── train_labels/
├── val/
├── val_labels/
├── test/
└── test_labels/
```

Mask boleh menggunakan nama yang sama dengan gambar atau akhiran `_L` (contoh `0001.png` dan `0001_L.png`). File `class_dict.csv` diperlukan untuk mengubah warna mask RGB menjadi indeks kelas.

Jangan mencampur file train, val, dan test. Folder test tidak digunakan untuk pelatihan.

## 3. Instalasi

### Google Colab (disarankan)

1. Buka notebook melalui badge **Buka di Google Colab** di atas atau pilih notebook dari tab GitHub di Colab.
2. Letakkan dataset CamVid di `MyDrive/Project-DL-Restorasi-Segmentasi/dataset/CamVid` di Google Drive. Jika berupa arsip `CamVid_dataset.tar`, sel setup akan mengekstraknya ke runtime Colab. Dataset tidak disertakan di repositori.
3. Jalankan sel setup pertama. Sel ini memasang Google Drive dan mengambil kode project langsung dari repositori GitHub ke runtime Colab.
4. Jika CamVid berada di lokasi lain, sesuaikan variabel `DRIVE_DATA_ROOT` pada sel setup. Jalankan sel pemeriksaan dataset sebelum training.

Checkpoint model dan hasil eksperimen disimpan di `outputs/` dan tidak disertakan di GitHub. Simpan atau unduh hasil yang ingin dipertahankan secara terpisah karena runtime Colab bersifat sementara.

PyTorch biasanya sudah tersedia di Colab. Bila belum, instal `torch` dan `torchvision` sesuai runtime dari [panduan instalasi resmi PyTorch](https://pytorch.org/get-started/locally/). Setelah itu jalankan:

```bash
pip install -r requirements.txt
```

### VS Code / Windows

Disarankan memakai Python 3.10 atau 3.11 dan virtual environment. Pelatihan dapat berjalan di CPU tetapi akan jauh lebih lambat.

```powershell
cd C:\Projects\Project-DL-Restorasi-Segmentasi
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika instalasi PyTorch bermasalah, instal PyTorch dan TorchVision dari halaman resmi PyTorch terlebih dahulu, lalu jalankan kembali instalasi dependensi lainnya.

## 4. Urutan menjalankan project

Jalankan perintah dari folder utama project.

### Langkah 1 – Periksa dataset

```bash
python scripts/check_dataset.py --data-root dataset/CamVid
```

Pastikan ketiga split (`train`, `val`, `test`) terdeteksi dan setiap gambar memiliki mask. Jika pemeriksaan gagal, perbaiki susunan folder/nama file dataset terlebih dahulu.

### Langkah 2 – Latih model restorasi DnCNN

```bash
python scripts/train_dncnn.py --data-root dataset/CamVid --epochs 10 --batch-size 8 --height 256 --width 352
```

Untuk uji coba awal di Colab, mulai dari 2–3 epoch. Setelah alur berjalan, tingkatkan epoch. Checkpoint disimpan ke `outputs/checkpoints/dncnn.pth`.

### Langkah 3 – Latih model segmentasi

Latih U-Net:

```bash
python scripts/train_segmentation.py --data-root dataset/CamVid --model unet --epochs 15 --batch-size 8 --height 256 --width 352
```

Latih DeepLabV3-MobileNetV3:

```bash
python scripts/train_segmentation.py --data-root dataset/CamVid --model deeplabv3 --epochs 15 --batch-size 4 --height 256 --width 352
```

DeepLabV3 dapat mengunduh bobot backbone MobileNetV3 pretrained ketika `--pretrained-backbone` digunakan. Koneksi internet diperlukan hanya pada pengunduhan bobot pertama kali.

### Langkah 4 – Bandingkan metode preprocessing

```bash
python scripts/compare_preprocessing.py --data-root dataset/CamVid --split test --limit 100
```

Skrip ini membandingkan CLAHE dan Bilateral Filter pada citra dengan Gaussian noise sintetis serta menyimpan PSNR, SSIM, dan waktu proses.

### Langkah 5 – Evaluasi restorasi

```bash
python scripts/evaluate_restoration.py --data-root dataset/CamVid --checkpoint outputs/checkpoints/dncnn.pth --split test --limit 100
```

Hasil CSV disimpan ke `outputs/tables/restoration_metrics.csv` dan beberapa contoh visual disimpan ke `outputs/figures/restoration/`.

### Langkah 6 – Evaluasi pipeline segmentasi

Contoh untuk U-Net:

```bash
python scripts/evaluate_segmentation_pipeline.py --data-root dataset/CamVid --seg-checkpoint outputs/checkpoints/segmentation_unet.pth --model unet --dncnn-checkpoint outputs/checkpoints/dncnn.pth --split test --limit 100
```

Untuk DeepLabV3, ganti `--model unet` menjadi `--model deeplabv3` dan gunakan checkpoint DeepLabV3.

Evaluasi membandingkan segmentasi pada: citra bersih, citra dengan Gaussian noise (sigma 25/255), dan citra yang dipulihkan oleh DnCNN. Metrik dihitung terhadap mask ground truth.

### Langkah 7 – Analisis fitur tambahan

```bash
python scripts/extract_features.py --data-root dataset/CamVid --split test --limit 100 --target-class 1
```

GLCM menghasilkan fitur tekstur (contrast, dissimilarity, homogeneity, energy, correlation, dan ASM). Hu Moments dihitung dari mask biner kelas target. Lihat `class_dict.csv` untuk mengetahui nama kelas yang sesuai dengan indeks.

### Langkah 8 – Prediksi satu citra

```bash
python scripts/predict.py --image path/to/image.png --dncnn-checkpoint outputs/checkpoints/dncnn.pth --seg-checkpoint outputs/checkpoints/segmentation_unet.pth --model unet --num-classes 32
```

Sesuaikan `--num-classes` dengan jumlah kelas yang terdeteksi dari `class_dict.csv` jika dataset yang dipakai bukan CamVid standar.

## 5. Eksperimen yang dirancang

| Tahap | Metode yang dibandingkan | Variasi parameter awal |
|---|---|---|
| Preprocessing | CLAHE, Bilateral Filter | clip limit; diameter dan sigma bilateral |
| Restorasi | DnCNN, Bilateral Filter, Median Filter | Gaussian noise sigma 15, 25, 50 |
| Segmentasi | U-Net, DeepLabV3-MobileNetV3 | ukuran input dan jumlah epoch |
| Ekstraksi fitur | GLCM, Hu Moments | kelas target, jarak dan sudut GLCM |
| Evaluasi | PSNR, SSIM, Pixel Accuracy, mIoU, Dice | per tingkat noise dan model |

Untuk memenuhi tugas secara ilmiah, jangan menuliskan hasil atau menyatakan satu metode terbaik sebelum eksperimen benar-benar dijalankan. Catat seed, jumlah epoch, ukuran citra, batch size, perangkat (CPU/GPU), dan waktu komputasi.

## 6. Struktur folder

```text
Project-DL-Restorasi-Segmentasi/
├── dataset/CamVid/                  # dataset tidak disertakan dalam ZIP
├── notebooks/Colab_Training.ipynb
├── scripts/
│   ├── check_dataset.py
│   ├── train_dncnn.py
│   ├── train_segmentation.py
│   ├── compare_preprocessing.py
│   ├── evaluate_restoration.py
│   ├── evaluate_segmentation_pipeline.py
│   ├── extract_features.py
│   └── predict.py
├── src/
│   ├── data/camvid.py
│   ├── models/dncnn.py
│   ├── models/unet.py
│   ├── models/segmentation.py
│   ├── features.py
│   ├── metrics.py
│   └── utils.py
├── outputs/                          # hasil eksperimen
├── requirements.txt
└── README.md
```

## 7. Batasan dan catatan akademik

- Dataset CamVid relatif kecil; gunakan augmentasi ringan dan laporkan keterbatasan jumlah data.
- DnCNN di project ini dilatih menggunakan Gaussian noise sintetis. Jangan mengklaim memulihkan semua jenis degradasi.
- DeepLabV3-MobileNetV3 menggunakan backbone MobileNetV3 dan head segmentasi yang disesuaikan dengan jumlah kelas. Dokumentasi resmi: [TorchVision DeepLabV3-MobileNetV3](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html).
- U-Net diimplementasikan sebagai baseline dari awal. Performa kedua model harus dibandingkan pada split test yang sama.
- GLCM dan Hu Moments merupakan analisis fitur klasik tambahan. Fitur ini tidak menggantikan representasi fitur yang dipelajari jaringan Deep Learning.
- Nilai metrik dalam laporan harus diambil dari file hasil program, bukan dibuat atau diperkirakan.
