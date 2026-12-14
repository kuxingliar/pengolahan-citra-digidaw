# Analisis Tutupan Kanopi Pohon di Lingkungan Kampus Menggunakan Metode Support Vector Machine dan K-Nearest Neighbor Berbasis Citra Drone

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kuxingliar/pengolahan-citra-digidaw/blob/main/K07_PCD_UAS_Tutupan_Kanopi_UHO.ipynb) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pcd-kanopi-uho.streamlit.app)

**Demo daring:** https://pcd-kanopi-uho.streamlit.app (unggah foto drone asli 4000×3000 agar luas dalam m² benar; GSD bawaan 4,1 cm/px)

Proyek Akhir (UAS) Pengolahan Citra Digital (EEA65058), Universitas Halu Oleo. Topik 11: tutupan pohon Kampus Hijau UHO dari foto udara.

Sistem ini memperkirakan persen dan luas tutupan kanopi pohon dari foto drone. Alurnya: praproses (CLAHE), segmentasi vegetasi (HSV, ExG + Otsu), penyempurnaan (Canny, opening, closing, komponen terhubung), lalu klasifikasi patch 32×32 dengan 18 ciri (warna HSV, proporsi hijau, tekstur GLCM, warna LAB a*/b*) memakai SVM dan k-NN. Evaluasi memakai IoU dan Dice piksel terhadap 20 foto beranotasi poligon, dengan validasi silang leave-one-block-out.

## Struktur repositori

```
pengolahan-citra-digidaw/
├── K07_PCD_UAS_Tutupan_Kanopi_UHO.ipynb        # notebook utama, bagian 0-11
├── app.py                    # demo web Streamlit
├── canopy/                   # modul pipeline (ditulis oleh bagian 10 notebook)
│   ├── preprocess.py         # resize, CLAHE LAB, filter Gaussian adaptif
│   ├── segment.py            # ambang HSV
│   ├── morph.py              # opening, closing, komponen terhubung, Canny
│   ├── features.py           # 18 ciri per patch (HSV, proporsi hijau, GLCM, LAB)
│   └── predict.py            # muat_model, predict_image
├── models/                   # scaler.joblib, svm.joblib, knn.joblib, info_model.json
├── anotasi/
│   ├── daftar_citra.csv      # 129 foto: koordinat, blok spasial, penanda anotasi
│   └── poligon_coco.json     # ground truth 20 foto (COCO, Roboflow)
├── results/                  # gambar dan tabel tiap tahap
└── requirements.txt
```

## Cara menjalankan

1. Unduh foto drone dari [Google Drive](https://drive.google.com/drive/folders/1atj4ZNy319P14mHKjfCLYwbueMSKiJfA?usp=sharing), lalu simpan di Google Drive `MyDrive/Citra Drone Kampus/` dan folder proyek di `MyDrive/Proyek-Kanopi-Kampus/`.
2. Buka `K07_PCD_UAS_Tutupan_Kanopi_UHO.ipynb` di Google Colab.
3. Jalankan sel bagian 0 (sel pemulihan) setiap sesi baru, lalu jalankan semua sel secara berurutan.
4. Sel yang lambat menyimpan hasilnya ke Drive (`results/dataset/metadata.csv`, `anotasi/fitur_grid18/`, `results/area/prediksi_129_18ciri.csv`). Hapus file tersebut bila ingin menghitung ulang dari nol.
5. Demo: jalankan bagian 11, lalu buka tautan Gradio yang muncul. Unggah citra drone, pilih model, dan atur parameter CLAHE dan morfologi.

Demo Streamlit (di komputer sendiri, dari folder repo ini):

```bash
pip install -r requirements.txt
streamlit run app.py
```

Demo daring sudah dipasang di Streamlit Community Cloud (Python 3.12): https://pcd-kanopi-uho.streamlit.app. Aplikasi gratis ini "tidur" bila lama tidak dibuka, jadi pembukaan pertama bisa butuh sekitar 30 detik.

Memakai modul tanpa notebook:

```python
import cv2
from canopy import muat_model, predict_image
models = muat_model('models')
hasil = predict_image(cv2.imread('foto.jpg'), models, 'svm', gsd_cm=4.1)
print(hasil['pct_model'], hasil['luas_m2'])
```

## Data

| Data | Keterangan |
|---|---|
| Foto drone | 131 foto 4000×3000 px, drone Potensic ATOM 2, Kampus Hijau UHO, Kendari. Sesi 4, 6, dan 12 Desember 2026, ketinggian sekitar 91–120 m, GSD sekitar 4,1 cm/piksel. Dua duplikat dibuang, tersisa 129 foto. Diambil oleh tim sendiri. Tautan: [Google Drive](https://drive.google.com/drive/folders/1atj4ZNy319P14mHKjfCLYwbueMSKiJfA?usp=sharing) |
| Ground truth | 20 foto (4 per blok spasial), 725 poligon tajuk pohon. Dibuat di Roboflow Annotate dengan bantuan Smart Polygon, lalu diperiksa dan dikoreksi manual. Aturan: hanya tajuk pohon (termasuk meranggas); semak, rumput, tanah, jalan, atap, dan bayangan bukan kanopi. |
| Uji tambahan | PTSC_0244 dan PTSC_0305 dengan poligon CVAT terpisah (`instances_default.json`), tidak ikut dilatih. |

Lisensi dan izin: foto diambil oleh tim di area Kampus Hijau UHO untuk tugas UAS mata kuliah Pengolahan Citra Digital, atas sepengetahuan dosen pengampu. Tidak ada izin terbang resmi terpisah dari pihak kampus. Data foto dan anotasi hanya untuk keperluan akademik dan pendidikan; penggunaan di luar itu perlu izin dari tim.

## Hasil utama

Evaluasi leave-one-block-out (5 blok, buffer 100 m) pada 20 foto beranotasi, level piksel terhadap poligon (`results/classification/iou_piksel_ringkasan.csv`):

| Metode | IoU gabungan | Dice | Presisi | Recall | Selisih tutupan (poin %) |
|---|---|---|---|---|---|
| SVM (RBF, tanpa bobot kelas) | 0,609 | 0,757 | 0,767 | 0,747 | 6,3 |
| k-NN (k=5) | 0,578 | 0,733 | 0,740 | 0,725 | 6,6 |
| HSV + morfologi | 0,550 | 0,710 | 0,642 | 0,793 | 7,4 |
| ExG + Otsu + morfologi | 0,279 | 0,437 | 0,484 | 0,398 | 23,4 |

Level patch (12.221 patch murni): SVM akurasi 0,937 dan F1 kanopi 0,860; k-NN akurasi 0,922 dan F1 kanopi 0,827.

Model final dijalankan pada 129 foto: tutupan rata-rata 26,6% (SVM; HSV + morfologi 33,6%). Perkiraan kasar luas kanopi pada area terliput (96,1 ha) sekitar 25,6 ha.

Uji di luar data latih (poligon CVAT terpisah): PTSC_0244 IoU SVM 0,221 vs HSV 0,379; PTSC_0305 IoU SVM 0,547 vs HSV 0,303. Pada kedua foto SVM cenderung melebihkan tutupan.

Pemilihan ciri (bagian 7.6, LOBO yang sama): menambah rata-rata/simpangan a* dan rata-rata b* LAB pada 15 ciri dasar menaikkan IoU SVM dari 0,586 menjadi 0,609; ExG dan proporsi hijau ambang longgar tidak memberi kenaikan berarti. Pasca-proses membuang gumpalan kanopi kecil (bagian 7.7) justru menurunkan IoU, sehingga tidak dipakai (`min_patch` = 1).

## Batasan

- GSD dan luas diturunkan dari ketinggian EXIF GPS dan asumsi sensor, sehingga luas bersifat perkiraan.
- Foto saling tumpang tindih tinggi, sehingga luas per foto tidak dijumlahkan. Luas kampus pada bagian 9.2 hanya perkiraan kasar (union jejak foto × rata-rata persen tutupan).
- Batas pohon dan semak rapat sulit dibedakan dari atas, sehingga poligon mengandung subjektivitas.
- Tajuk hijau gelap atau teduh sering terlewat karena saturasinya rendah; ciri LAB (bagian 7.6) hanya sedikit membantu.
- Sekitar 70% salah deteksi berwarna hijau (rumput, semak). Tanpa data ketinggian (DSM), semak rapat sulit dibedakan dari tajuk pohon.
- Model dilatih pada kondisi kampus UHO musim kemarau; pada foto lain dengan rumput hijau segar atau ketinggian terbang berbeda, rumput dapat terdeteksi sebagai kanopi.
- Ciri proporsi hijau memakai ambang HSV yang sama dengan segmentasi; sumbangannya diuji dengan ablasi (bagian 7.3).

## Pernyataan penggunaan AI

| Alat | Dipakai untuk |
|---|---|
| Claude (Anthropic) | Saran rancangan pipeline dan evaluasi, penulisan dan perapian kode notebook, draf teks penjelasan |
| Gemini (Google) | Saran kode tahap lanjutan (luas, demo web) |
| Roboflow Smart Polygon (SAM) | Bantuan membuat poligon awal, lalu dikoreksi manual |

Seluruh kode dijalankan, angka diperiksa, dan rujukan diverifikasi sendiri oleh tim.

## Riwayat perubahan

Lihat riwayat commit repositori.
