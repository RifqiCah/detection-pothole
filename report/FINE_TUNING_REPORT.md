# Laporan Eksperimen Full Fine-Tuning YOLO11n untuk Deteksi Pothole

## 1. Ringkasan eksperimen

Eksperimen membandingkan dua skenario **full fine-tuning** YOLO11n:

1. **Baseline** — menggunakan 99 citra train asli.
2. **Augmented** — menggunakan citra train asli ditambah tiga varian offline per citra: mixed rotation, Gaussian blur, dan penyesuaian brightness ±15%.

Kedua eksperimen dimulai dari bobot `yolo11n.pt` pretrained COCO. Tidak ada layer yang dibekukan (`freeze: null`), sehingga backbone, neck, dan detection head diperbarui selama training. Checkpoint final dipilih berdasarkan **F1-score tertinggi pada validation set**, bukan berdasarkan test set.

## 2. Dataset awal

Konfigurasi sumber: `dataset/original/data.yaml`

| Split | Jumlah citra | Jumlah label | Jumlah objek pothole | Digunakan untuk |
| --- | ---: | ---: | ---: | --- |
| Train | 99 | 99 | 231 | Optimasi bobot model |
| Validation | 21 | 21 | 45 | Pemilihan checkpoint berdasarkan F1 |
| Test | 21 | 21 | 56 | Evaluasi akhir satu kali |
| **Total** | **141** | **141** | **332** | — |

Informasi dataset:

- Jumlah kelas: `1`
- Nama kelas: `pothole`
- Format anotasi: YOLO detection (`class x_center y_center width height`, ternormalisasi)
- Tidak ditemukan label kosong pada ketiga split.
- Sumber metadata: Roboflow, project `pothole-detection-combined`, version `1`, lisensi `CC BY 4.0`.

Validation dan test tidak diubah pada seluruh eksperimen agar tidak terjadi augmentation leakage.

## 3. Desain dataset eksperimen

### 3.1 Baseline

Baseline menggunakan split train asli:

| Komponen | Nilai |
| --- | ---: |
| Citra train | 99 |
| Label train | 99 |
| Objek pothole | 231 |
| Augmentasi offline | Tidak ada |

### 3.2 Augmented

Setiap citra train asli dipertahankan dan dibuatkan tepat tiga salinan tambahan.

| Transformasi | Konfigurasi | Penyesuaian label |
| --- | --- | --- |
| Mixed rotation | Satu kategori dipilih per citra: 60% sudut kontinu `−15°..+15°`, 20% clockwise 90°, dan 20% counterclockwise 90° | Bounding box ditransformasikan mengikuti rotasi, di-clip ke batas citra, lalu dikonversi kembali menjadi axis-aligned YOLO box |
| Gaussian blur | Kernel dipilih deterministik dari `3×3` atau `5×5`, `sigma=0` | Bounding box tidak berubah |
| Brightness | Faktor multiplikatif dipilih uniform dari `0.85..1.15` atau `−15%..+15%`, kemudian pixel di-clip ke `[0,255]` | Bounding box tidak berubah |

Semua pemilihan kategori rotasi, sudut, kernel blur, dan brightness menggunakan seed `42`, sehingga dataset dapat direproduksi. Untuk rotasi kecil, area kosong setelah transformasi diisi dengan nilai RGB `(114,114,114)`.

Distribusi rotasi yang terealisasi pada 99 citra dengan seed 42:

| Kategori rotasi | Jumlah citra | Proporsi aktual |
| --- | ---: | ---: |
| Sudut kontinu `−15°..+15°` | 61 | 61.62% |
| Clockwise 90° | 21 | 21.21% |
| Counterclockwise 90° | 17 | 17.17% |
| **Total varian rotasi** | **99** | **100%** |

Rentang sudut kecil yang benar-benar terambil adalah `−14.779°` sampai `+14.121°`.

| Komponen | Nilai |
| --- | ---: |
| Citra asli | 99 |
| Varian rotasi | 99 |
| Varian blur | 99 |
| Varian brightness | 99 |
| **Total citra train** | **396** |
| **Total label** | **396** |
| **Total objek pothole** | **924** |

### 3.3 Landasan referensi augmentasi

Konfigurasi augmentasi merupakan adaptasi dari dua paper pothole detection berikut:

1. [Byenkya, Rose, dan Nixson (2026), *Adaptive object detection in dynamic road environments using YOLOv11 with continuous learning for Real-Time obstacle detection*](https://doi.org/10.1007/s44163-025-00828-2). Paper ini menggunakan rotasi acak `−15°..+15°`, rotasi 90° clockwise/counterclockwise, brightness `−15%..+15%`, dan Gaussian blur.
2. [Kaisar, Rahman, dan Kabir (2026), *A lightweight deep learning framework for image-based pothole classification and real-time video-based pothole detection*](https://doi.org/10.1038/s41598-026-64199-z). Paper ini menggunakan rotasi acak `−15°..+15°`, Gaussian/motion blur kernel `3×3` atau `5×5`, serta hanya menerapkan augmentasi pada training subset.

Paper pertama menyatakan probabilitas rotasi 90° tidak sama, tetapi tidak mempublikasikan angka probabilitasnya. Oleh karena itu, probabilitas `60%` rotasi kecil, `20%` clockwise 90°, dan `20%` counterclockwise 90° merupakan **asumsi eksperimen yang dinyatakan secara eksplisit**, dengan rotasi kecil dibuat lebih dominan karena lebih merepresentasikan variasi kemiringan kamera normal. Konfigurasi ini merupakan adaptasi berbasis literatur, bukan replikasi persis salah satu paper.

## 4. Model dan strategi fine-tuning

| Parameter | Konfigurasi |
| --- | --- |
| Arsitektur | YOLO11n object detection |
| Initial checkpoint | `yolo11n.pt` pretrained COCO |
| Strategi | Full fine-tuning |
| Frozen layer | Tidak ada (`freeze: null`) |
| Parameter model | 2,590,035 |
| Parameter dengan gradient | 2,590,019 |
| Transfer bobot pretrained | 493 dari 499 item |
| Jumlah kelas output | 1 (`pothole`) |
| Compute | 6.5 GFLOPs |

## 5. Konfigurasi training

Semua parameter berikut identik untuk baseline dan augmented, kecuali dataset dan perangkat GPU.

| Parameter | Konfigurasi |
| --- | --- |
| Epoch maksimum | 100 |
| Image size | 640 × 640 pixel |
| Batch size | 16 |
| Optimizer | `auto` → efektif memilih AdamW |
| Learning rate awal efektif | `0.002` |
| Momentum efektif | `0.9` |
| LR scheduler | Linear (`cos_lr: false`) |
| LR akhir tercatat | sekitar `3.98e-5` |
| Warm-up | 3 epoch |
| Warm-up momentum | `0.8` |
| Warm-up bias LR | `0.1` |
| Weight decay | `0.0005` |
| Early stopping | Dinonaktifkan (`patience: 0`) |
| Seed | `42` |
| Deterministic | `true` |
| Mixed precision | AMP aktif |
| Workers | 2 |
| Baseline device | CUDA GPU `0` — NVIDIA GeForce RTX 3060 |
| Augmented device | CUDA GPU `1` — NVIDIA GeForce RTX 3060 |

Catatan: nilai default `lr0: 0.01` pada `args.yaml` diabaikan karena `optimizer: auto`. Log training menunjukkan optimizer efektif `AdamW(lr=0.002, momentum=0.9)`.

### 5.1 Konfigurasi loss

YOLO mengoptimalkan gabungan loss deteksi berikut:

| Komponen | Gain |
| --- | ---: |
| Box localization loss | 7.5 |
| Classification loss | 0.5 |
| Distribution Focal Loss (DFL) | 1.5 |

Loss digunakan untuk optimasi dan diagnosis konvergensi, bukan sebagai metrik evaluasi akhir.

### 5.2 Augmentasi online yang dikendalikan

Untuk mengisolasi pengaruh tiga augmentasi offline yang diuji, augmentasi online berikut dinonaktifkan pada baseline dan augmented:

| Parameter | Nilai |
| --- | ---: |
| `hsv_h`, `hsv_s`, `hsv_v` | 0.0 |
| `degrees`, `translate`, `scale`, `shear`, `perspective` | 0.0 |
| `flipud`, `fliplr` | 0.0 |
| `mosaic`, `mixup`, `copy_paste`, `erasing` | 0.0 |

## 6. Pemilihan checkpoint

Pada setiap epoch, F1 validation dihitung dari precision dan recall:

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Jika F1 validation saat itu lebih tinggi daripada seluruh epoch sebelumnya, checkpoint disalin menjadi `weights/best_f1.pt`. Test set tidak digunakan dalam proses pemilihan model.

| Eksperimen | Epoch terpilih | Precision validation | Recall validation | F1 validation |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 46 | **0.8640** | 0.3778 | 0.5257 |
| Augmented mixed rotation | 77 | 0.7570 | **0.6230** | **0.6835** |

Pemilihan epoch sebelum epoch 100 menunjukkan bahwa performa validation telah jenuh dan kemudian cenderung mengalami overfitting, meskipun training tetap dijalankan penuh agar kedua eksperimen mengikuti protokol 100 epoch yang sama.

## 7. Protokol evaluasi akhir

Checkpoint `best_f1.pt` masing-masing eksperimen dievaluasi pada test set asli yang berisi 21 citra dan 56 objek.

Metrik akhir:

- **Precision** — rasio jumlah deteksi pothole yang benar (*true positive*, TP) terhadap seluruh prediksi yang diklasifikasikan sebagai pothole, baik benar maupun salah (*false positive*, FP). Precision dihitung menggunakan persamaan:

  $$
  \text{Precision}=\frac{TP}{TP+FP}
  $$

  Nilai precision yang tinggi menunjukkan bahwa model menghasilkan sedikit deteksi palsu.

- **Recall** — rasio jumlah pothole yang berhasil dideteksi terhadap seluruh pothole yang terdapat pada anotasi ground truth, termasuk pothole yang tidak terdeteksi (*false negative*, FN). Recall dihitung menggunakan persamaan:

  $$
  \text{Recall}=\frac{TP}{TP+FN}
  $$

  Nilai recall yang tinggi menunjukkan bahwa model mampu menemukan sebagian besar pothole yang terdapat dalam citra.

- **F1-score** — rata-rata harmonik antara precision dan recall yang digunakan untuk menilai keseimbangan antara kesalahan deteksi positif dan objek yang tidak terdeteksi. F1-score dihitung menggunakan persamaan:

  $$
  F1=2\times\frac{\text{Precision}\times\text{Recall}}{\text{Precision}+\text{Recall}}
  $$

  Nilai F1-score akan tinggi apabila precision dan recall sama-sama tinggi.

- **Mean matched Intersection over Union (IoU)** — rata-rata tingkat tumpang tindih antara bounding box prediksi dan bounding box ground truth yang berhasil dipasangkan sebagai *true positive*. IoU untuk satu pasangan bounding box dihitung menggunakan persamaan:

  $$
  IoU=\frac{\text{luas irisan bounding box}}{\text{luas gabungan bounding box}}
  $$

  Pencocokan dilakukan secara *greedy* dan satu-ke-satu pada kelas yang sama. Prediksi diproses berdasarkan urutan confidence, kemudian dipasangkan dengan ground truth yang belum digunakan dan memiliki IoU tertinggi. Setiap bounding box ground truth hanya dapat dipasangkan dengan satu prediksi. Dalam penelitian ini, pasangan diterima apabila memiliki IoU minimal `0.50`, sedangkan prediksi menggunakan confidence minimal `0.25`. Mean matched IoU mengukur ketepatan lokalisasi bounding box yang berhasil dideteksi, tetapi tidak secara langsung memperhitungkan *false positive* atau *false negative*.

Konfigurasi Mean IoU:

| Parameter | Nilai |
| --- | ---: |
| Confidence threshold | 0.25 |
| Minimum IoU untuk match | 0.50 |
| NMS IoU | 0.70 |

## 8. Hasil akhir test set

| Metrik | Fine-Tuning Baseline | Fine-Tuning Augmented | Selisih absolut |
| --- | ---: | ---: | ---: |
| Precision | 0.7084 | **0.9442** | +0.2358 |
| Recall | 0.4339 | **0.6040** | +0.1701 |
| F1-score | 0.5382 | **0.7367** | +0.1985 |
| Mean matched IoU | 0.7147 | **0.7617** | +0.0470 |

Peningkatan relatif augmented terhadap baseline:

| Metrik | Peningkatan relatif |
| --- | ---: |
| Precision | +33.28% |
| Recall | +39.19% |
| F1-score | +36.88% |
| Mean matched IoU | +6.58% |

## 9. Kesimpulan

Dengan konfigurasi full fine-tuning yang sama, dataset augmented mixed rotation menghasilkan nilai test yang lebih tinggi daripada baseline pada seluruh metrik. Peningkatan relatif terbesar terjadi pada recall (`39.19%`), diikuti F1-score (`36.88%`) dan precision (`33.28%`). Ini menunjukkan bahwa variasi orientasi campuran, blur, dan pencahayaan membantu model menemukan lebih banyak pothole sekaligus meningkatkan keseimbangan precision–recall dan kualitas lokalisasi bounding box.

Model fine-tuning yang direkomendasikan berdasarkan protokol ini adalah:

```text
runs/detect/runs/comparative_mixed_rotation/augmented_job/augmented_mixed_rotation/weights/best_f1.pt
```

## 10. Artefak eksperimen

| Artefak | Lokasi |
| --- | --- |
| Script eksperimen | `run_comparative_experiment.py` |
| Dataset asli | `dataset/original/` |
| Dataset augmented | `dataset/augmented/mixed_rotation/` |
| Konfigurasi augmented | `dataset/augmented/mixed_rotation/data.yaml` |
| Log baseline | `logs/baseline_f1_train.log` |
| Log augmented | `logs/augmented_mixed_rotation_train.log` |
| Summary baseline | `runs/comparative_f1/baseline_job/comparison_summary.json` |
| Summary augmented | `runs/comparative_mixed_rotation/augmented_job/comparison_summary.json` |
| Model baseline terpilih | `runs/detect/runs/comparative_f1/baseline_job/baseline/weights/best_f1.pt` |
| Model augmented terpilih | `runs/detect/runs/comparative_mixed_rotation/augmented_job/augmented_mixed_rotation/weights/best_f1.pt` |
