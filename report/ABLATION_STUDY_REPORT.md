# Laporan Studi Ablasi Augmentasi YOLO11n untuk Deteksi Pothole

## 1. Ringkasan penelitian

Studi ablasi ini dilakukan untuk mengukur kontribusi tiga transformasi
augmentasi terhadap performa YOLO11n dalam mendeteksi pothole:

- **R** — mixed rotation;
- **G** — Gaussian blur;
- **B** — brightness adjustment.

Eksperimen menggunakan desain faktorial lengkap \(2^3\), sehingga seluruh
kombinasi keadaan aktif dan tidak aktif dari ketiga transformasi diuji. Delapan
konfigurasi yang dibandingkan adalah C0, R, G, B, RG, RB, GB, dan RGB.

Setiap konfigurasi memiliki tepat 396 entri training atau empat entri untuk
setiap gambar sumber. Slot transformasi yang tidak diaktifkan diganti dengan
salinan original yang identik. Pendekatan ini menjaga jumlah sampel, jumlah
batch, dan jumlah pembaruan parameter per epoch tetap sama pada seluruh
konfigurasi.

Hasil utama eksperimen adalah sebagai berikut:

- F1 validation tertinggi diperoleh **RB**, yaitu `0.7628`;
- precision test tertinggi diperoleh **RGB**, yaitu `0.9442`;
- recall test dan F1 test tertinggi diperoleh **G**, masing-masing `0.6506`
  dan `0.7403`;
- mean matched IoU tertinggi diperoleh **GB**, yaitu `0.7728`;
- seluruh konfigurasi augmentasi menghasilkan F1 test lebih tinggi daripada
  C0;
- Gaussian blur memberikan efek utama rata-rata terbesar terhadap F1 test,
  diikuti brightness dan rotation.

## 2. Tujuan studi ablasi

Eksperimen dirancang untuk menjawab pertanyaan berikut:

1. Apakah peningkatan performa berasal dari variasi augmentasi atau hanya dari
   bertambahnya frekuensi gambar diproses selama training?
2. Berapa kontribusi rotation, Gaussian blur, dan brightness apabila digunakan
   secara individual?
3. Apakah penggabungan dua atau tiga transformasi selalu menghasilkan performa
   lebih tinggi daripada penggunaan satu transformasi?
4. Transformasi mana yang paling berpengaruh terhadap precision, recall,
   F1-score, dan ketepatan lokalisasi bounding box?

## 3. Dataset sumber

Konfigurasi sumber menggunakan `dataset/original/data.yaml` dengan satu kelas objek,
yaitu `pothole`.

| Split | Jumlah gambar | Jumlah label | Jumlah objek pothole | Fungsi |
| --- | ---: | ---: | ---: | --- |
| Train | 99 | 99 | 231 | Optimasi parameter model |
| Validation | 21 | 21 | 45 | Pemilihan checkpoint berdasarkan F1 |
| Test | 21 | 21 | 56 | Evaluasi akhir setiap konfigurasi |
| **Total** | **141** | **141** | **332** | — |

Anotasi menggunakan format YOLO detection:

```text
class_id x_center y_center width height
```

Koordinat bounding box dinormalisasi terhadap lebar dan tinggi gambar.
Validation dan test selalu menggunakan gambar serta anotasi original tanpa
augmentasi.

## 4. Desain eksperimen faktorial

### 4.1 Faktor yang diuji

| Simbol | Faktor | Keadaan tidak aktif | Keadaan aktif |
| --- | --- | --- | --- |
| R | Mixed rotation | Salinan original | Satu varian mixed rotation |
| G | Gaussian blur | Salinan original | Satu varian Gaussian blur |
| B | Brightness | Salinan original | Satu varian brightness |

### 4.2 Susunan empat entri per gambar sumber

| Konfigurasi | Original | Slot rotation | Slot blur | Slot brightness | Total entri |
| --- | --- | --- | --- | --- | ---: |
| C0 | Original | Original | Original | Original | 396 |
| R | Original | Rotation | Original | Original | 396 |
| G | Original | Original | Blur | Original | 396 |
| B | Original | Original | Original | Brightness | 396 |
| RG | Original | Rotation | Blur | Original | 396 |
| RB | Original | Rotation | Original | Brightness | 396 |
| GB | Original | Original | Blur | Brightness | 396 |
| RGB | Original | Rotation | Blur | Brightness | 396 |

Setiap konfigurasi memuat 396 label dan 924 anotasi objek. Salinan original
pada slot kontrol memiliki isi piksel dan label yang identik dengan gambar
sumber. Salinan tersebut bukan transformasi baru, melainkan kontrol agar semua
konfigurasi memiliki jumlah langkah optimasi yang sebanding.

### 4.3 Peran C0 sebagai kontrol

C0 terdiri atas empat kemunculan gambar original untuk setiap gambar sumber.
Konfigurasi ini digunakan sebagai pembanding utama studi ablasi karena jumlah
entri dan jumlah batch per epoch sama dengan seluruh konfigurasi augmentasi.

Dengan demikian, selisih antara konfigurasi augmentasi dan C0 lebih tepat
merepresentasikan pengaruh variasi visual yang diperkenalkan oleh transformasi,
bukan sekadar pengaruh bertambahnya jumlah pembaruan parameter.

## 5. Konfigurasi augmentasi

Seluruh varian transformasi dibuat secara offline dengan seed `42`. Varian
rotation, blur, dan brightness yang sama digunakan pada setiap konfigurasi yang
mengaktifkan faktor tersebut. Karena itu, perbandingan antarkonfigurasi tidak
dipengaruhi oleh pengambilan nilai augmentasi acak yang berbeda.

### 5.1 Mixed rotation

Satu jenis rotasi dipilih untuk setiap gambar sumber menggunakan probabilitas:

| Jenis rotasi | Probabilitas rancangan | Jumlah aktual | Proporsi aktual |
| --- | ---: | ---: | ---: |
| Sudut kontinu `−15°..+15°` | 60% | 61 | 61.62% |
| Clockwise 90° | 20% | 21 | 21.21% |
| Counterclockwise 90° | 20% | 17 | 17.17% |
| **Total** | **100%** | **99** | **100%** |

Rentang sudut kontinu yang terealisasi adalah `−14.779°` sampai `+14.121°`.
Rotasi sudut kecil dilakukan pada canvas berukuran tetap. Area kosong setelah
rotasi diisi dengan nilai RGB `(114,114,114)`.

Bounding box ditransformasikan mengikuti empat titik sudut bounding box awal.
Koordinat hasil transformasi di-clip ke batas gambar, kemudian dikonversi
kembali menjadi bounding box axis-aligned dalam format YOLO. Untuk rotasi 90°,
posisi pusat dan ukuran bounding box ditransformasikan secara geometris sesuai
arah rotasi.

### 5.2 Gaussian blur

Gaussian blur menggunakan `sigma=0` dan kernel yang dipilih dari `3×3` atau
`5×5`.

| Kernel | Jumlah gambar | Proporsi |
| --- | ---: | ---: |
| `3×3` | 48 | 48.48% |
| `5×5` | 51 | 51.52% |
| **Total** | **99** | **100%** |

Blur hanya mengubah nilai piksel sehingga anotasi bounding box tidak berubah.

### 5.3 Brightness adjustment

Brightness diubah secara multiplikatif menggunakan faktor yang diambil dari
distribusi uniform:

```text
brightness_factor ~ Uniform(0.85, 1.15)
```

Transformasi piksel dapat dituliskan sebagai:

```text
pixel_baru = clip(pixel_asli × brightness_factor, 0, 255)
```

Rentang faktor yang benar-benar terambil adalah `0.8563` sampai `1.1439`, atau
sekitar `−14.37%` sampai `+14.39%`. Bounding box tidak berubah karena brightness
tidak mengubah geometri gambar.

### 5.4 Referensi augmentasi

Konfigurasi transformasi merupakan adaptasi dari:

1. [Byenkya, Rose, dan Nixson (2026), *Adaptive object detection in dynamic road environments using YOLOv11 with continuous learning for Real-Time obstacle detection*](https://doi.org/10.1007/s44163-025-00828-2). Penelitian tersebut menggunakan rotasi acak `−15°..+15°`, rotasi 90° clockwise/counterclockwise, brightness `−15%..+15%`, dan Gaussian blur.
2. [Kaisar, Rahman, dan Kabir (2026), *A lightweight deep learning framework for image-based pothole classification and real-time video-based pothole detection*](https://doi.org/10.1038/s41598-026-64199-z). Penelitian tersebut menggunakan rotasi acak `−15°..+15°`, Gaussian/motion blur dengan kernel `3×3` atau `5×5`, serta menerapkan augmentasi hanya pada training subset.

Probabilitas `60/20/20` untuk mixed rotation merupakan asumsi eksperimen karena
referensi menyebutkan probabilitas rotasi 90° tidak sama, tetapi tidak
menyediakan angka probabilitas secara rinci. Konfigurasi ini merupakan adaptasi
berbasis literatur, bukan replikasi persis salah satu penelitian.

## 6. Model dan strategi pelatihan

| Parameter | Konfigurasi |
| --- | --- |
| Arsitektur | YOLO11n object detection |
| Initial checkpoint | `yolo11n.pt` pretrained COCO |
| Strategi | Full fine-tuning |
| Frozen layer | Tidak ada (`freeze: null`) |
| Jumlah kelas | 1 (`pothole`) |
| Parameter model | 2,590,035 |
| Parameter dengan gradient | 2,590,019 |
| Transfer bobot pretrained | 493 dari 499 item |
| Compute model | 6.5 GFLOPs |

Backbone, neck, dan detection head diperbarui selama training. Eksperimen ini
bukan feature extraction karena layer feature extractor tidak dibekukan.

## 7. Konfigurasi training

Seluruh konfigurasi menggunakan parameter training yang sama.

| Parameter | Nilai |
| --- | --- |
| Epoch | 100 |
| Image size | `640×640` piksel |
| Batch size | 16 |
| Batch per epoch | 25 |
| Optimizer | `auto`, efektif memilih AdamW |
| Learning rate awal efektif | `0.002` |
| Momentum efektif | `0.9` |
| Weight decay | `0.0005` |
| LR scheduler | Linear (`cos_lr: false`) |
| Warm-up | 3 epoch |
| Warm-up momentum | `0.8` |
| Warm-up bias learning rate | `0.1` |
| Early stopping | Dinonaktifkan (`patience: 0`) |
| Seed | `42` |
| Deterministic | `true` |
| Mixed precision | AMP aktif |
| Workers | 2 |
| GPU C0–GB | CUDA `0`, NVIDIA GeForce RTX 3060 |
| GPU RGB | CUDA `1`, NVIDIA GeForce RTX 3060 |

Nilai `lr0: 0.01` yang tercatat pada `args.yaml` tidak digunakan secara langsung
karena `optimizer: auto`. Log training menunjukkan optimizer efektif
`AdamW(lr=0.002, momentum=0.9)`.

### 7.1 Komponen loss

| Komponen loss | Gain |
| --- | ---: |
| Box localization loss | 7.5 |
| Classification loss | 0.5 |
| Distribution Focal Loss | 1.5 |

Loss digunakan untuk mengoptimalkan parameter dan memantau konvergensi, bukan
sebagai metrik evaluasi akhir.

### 7.2 Augmentasi online

Augmentasi online dinonaktifkan agar perubahan performa dapat dikaitkan dengan
faktor offline yang diuji.

| Parameter | Nilai |
| --- | ---: |
| `hsv_h`, `hsv_s`, `hsv_v` | 0.0 |
| `degrees`, `translate`, `scale`, `shear`, `perspective` | 0.0 |
| `flipud`, `fliplr` | 0.0 |
| `mosaic`, `mixup`, `cutmix`, `copy_paste` | 0.0 |
| `erasing`, `bgr` | 0.0 |

## 8. Pemilihan checkpoint

Setiap konfigurasi dijalankan selama 100 epoch. Pada setiap epoch, F1
validation dihitung menggunakan:

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

Apabila F1 validation pada suatu epoch lebih tinggi daripada seluruh epoch
sebelumnya, checkpoint saat itu disalin sebagai `weights/best_f1.pt`. Model
yang digunakan untuk evaluasi akhir adalah `best_f1.pt`, bukan checkpoint yang
dipilih berdasarkan mAP.

Test set tidak digunakan untuk menentukan epoch terbaik.

## 9. Definisi metrik evaluasi

### 9.1 Precision

Precision mengukur proporsi prediksi pothole yang benar terhadap seluruh
prediksi pothole:

$$
Precision=\frac{TP}{TP+FP}
$$

Precision tinggi menunjukkan jumlah false positive yang rendah.

### 9.2 Recall

Recall mengukur proporsi pothole ground truth yang berhasil ditemukan:

$$
Recall=\frac{TP}{TP+FN}
$$

Recall tinggi menunjukkan jumlah pothole yang terlewat atau false negative
yang rendah.

### 9.3 F1-score

F1-score merupakan rata-rata harmonik precision dan recall:

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

F1 tinggi hanya dapat diperoleh apabila precision dan recall sama-sama tinggi.

### 9.4 Mean matched Intersection over Union

Intersection over Union untuk satu pasang bounding box dihitung menggunakan:

$$
IoU=\frac{Luas\ irisan}{Luas\ gabungan}
$$

Prediksi diurutkan berdasarkan confidence, lalu dicocokkan secara greedy,
satu-ke-satu, dan pada kelas yang sama dengan ground truth yang belum digunakan.
Pasangan diterima apabila IoU minimal `0.50`. Mean matched IoU merupakan
rata-rata IoU pasangan true positive yang berhasil dicocokkan.

| Parameter evaluasi IoU | Nilai |
| --- | ---: |
| Confidence minimum | 0.25 |
| IoU minimum untuk pasangan | 0.50 |
| NMS IoU | 0.70 |

Mean matched IoU mengukur kualitas lokalisasi pada deteksi yang berhasil, tetapi
tidak secara langsung menghukum false positive atau false negative. Oleh karena
itu, metrik ini harus dibaca bersama precision, recall, dan F1.

## 10. Hasil validation

| Konfigurasi | Epoch terpilih | Precision validation | Recall validation | F1 validation |
| --- | ---: | ---: | ---: | ---: |
| C0 | 20 | 0.8327 | 0.4889 | 0.6161 |
| R | 10 | 0.6749 | **0.7556** | 0.7129 |
| G | 21 | 0.8199 | 0.5556 | 0.6623 |
| B | 22 | 0.8369 | 0.5556 | 0.6678 |
| RG | 14 | 0.7803 | 0.6317 | 0.6982 |
| RB | 32 | **0.8604** | 0.6851 | **0.7628** |
| GB | 21 | 0.8545 | 0.5556 | 0.6733 |
| RGB | 77 | 0.7570 | 0.6230 | 0.6835 |

RB menghasilkan keseimbangan precision dan recall terbaik pada validation.
Rotation tanpa blur atau brightness menghasilkan recall validation tertinggi,
tetapi precision-nya lebih rendah daripada konfigurasi lain.

Epoch terpilih berada pada rentang 10 sampai 77, meskipun seluruh training
dijalankan hingga epoch 100. Hal ini menunjukkan bahwa performa validation
terbaik tidak selalu terjadi pada akhir training.

## 11. Hasil akhir test

| Konfigurasi | Precision test | Recall test | F1 test | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| C0 | 0.6999 | 0.5179 | 0.5953 | 0.7427 |
| R | 0.6746 | 0.6250 | 0.6489 | 0.7169 |
| G | 0.8586 | **0.6506** | **0.7403** | 0.7295 |
| B | 0.8861 | 0.5556 | 0.6830 | 0.7544 |
| RG | 0.8037 | 0.5849 | 0.6771 | 0.7345 |
| RB | 0.9334 | 0.5714 | 0.7089 | 0.7571 |
| GB | 0.8128 | 0.6250 | 0.7066 | **0.7728** |
| RGB | **0.9442** | 0.6040 | 0.7367 | 0.7617 |

Tidak ada satu konfigurasi yang menjadi nilai tertinggi pada seluruh metrik.
G menghasilkan recall dan F1 tertinggi, RGB menghasilkan precision tertinggi,
sedangkan GB menghasilkan mean matched IoU tertinggi.

## 12. Peningkatan terhadap C0

| Konfigurasi | Selisih F1 test | Peningkatan relatif terhadap C0 |
| --- | ---: | ---: |
| R | +0.0536 | +9.00% |
| G | **+0.1450** | **+24.36%** |
| B | +0.0877 | +14.74% |
| RG | +0.0818 | +13.74% |
| RB | +0.1136 | +19.09% |
| GB | +0.1114 | +18.71% |
| RGB | +0.1414 | +23.76% |

Seluruh konfigurasi transformasi meningkatkan F1 test terhadap C0. Peningkatan
terbesar diperoleh G, diikuti sangat dekat oleh RGB. Selisih F1 antara G dan RGB
hanya `0.0036`, sehingga perbedaan tersebut tidak cukup untuk menyatakan
keunggulan substantif berdasarkan satu pengulangan eksperimen.

### 12.1 Perbandingan tambahan dengan baseline berukuran asli

Baseline berukuran asli memproses 99 entri per epoch, sedangkan C0 memproses 396
entri per epoch.

| Konfigurasi | Entri training per epoch | F1 test |
| --- | ---: | ---: |
| Baseline berukuran asli | 99 | 0.5382 |
| C0 | 396 | 0.5953 |

C0 meningkatkan F1 sebesar `0.0571` tanpa memperkenalkan perubahan piksel.
Hasil ini menunjukkan bahwa sebagian peningkatan dapat berasal dari frekuensi
paparan data dan bertambahnya jumlah langkah optimasi. Oleh sebab itu, C0 lebih
tepat digunakan sebagai kontrol utama untuk menilai kontribusi transformasi
dalam studi ablasi ini.

## 13. Analisis efek faktorial

### 13.1 Metode perhitungan efek

Efek utama suatu faktor dihitung sebagai:

$$
Efek(X)=\overline{Metrik}_{X\ aktif}-\overline{Metrik}_{X\ tidak\ aktif}
$$

Perhitungan dirata-ratakan terhadap seluruh keadaan dua faktor lainnya. Efek
positif menunjukkan peningkatan rata-rata ketika faktor diaktifkan, sedangkan
efek negatif menunjukkan penurunan rata-rata.

### 13.2 Efek utama terhadap F1

| Faktor | Efek pada F1 validation | Efek pada F1 test |
| --- | ---: | ---: |
| Rotation | **+0.0595** | +0.0116 |
| Gaussian blur | −0.0106 | **+0.0562** |
| Brightness | +0.0245 | +0.0434 |

Interpretasi:

- rotation memberikan peningkatan rata-rata terbesar pada validation;
- Gaussian blur memberikan peningkatan rata-rata terbesar pada test;
- brightness memberikan efek positif pada validation dan test;
- efek Gaussian blur berbeda antara validation dan test, sehingga manfaatnya
  sensitif terhadap karakteristik data evaluasi.

### 13.3 Efek interaksi terhadap F1

| Efek faktorial | F1 validation | F1 test |
| --- | ---: | ---: |
| R | +0.0595 | +0.0116 |
| G | −0.0106 | +0.0562 |
| B | +0.0245 | +0.0434 |
| R×G | −0.0365 | −0.0282 |
| R×B | −0.0069 | +0.0164 |
| G×B | −0.0263 | −0.0304 |
| R×G×B | −0.0060 | +0.0302 |

Interaksi negatif R×G dan G×B menunjukkan bahwa manfaat dua transformasi
tersebut tidak bersifat aditif pada seluruh kondisi. Interaksi R×B pada test
bernilai positif, sedangkan interaksi tiga faktor juga positif pada test.
Nilai interaksi tetap perlu ditafsirkan secara hati-hati karena setiap
konfigurasi dijalankan satu kali dengan satu seed.

## 14. Analisis konfigurasi individual

### 14.1 Rotation

R meningkatkan recall test dari `0.5179` menjadi `0.6250`, tetapi precision
turun dari `0.6999` menjadi `0.6746`. F1 tetap meningkat dari `0.5953` menjadi
`0.6489`. Rotation cenderung membuat model menemukan lebih banyak pothole,
dengan konsekuensi bertambahnya proporsi prediksi positif yang salah.

### 14.2 Gaussian blur

G menghasilkan recall test `0.6506` dan F1 test `0.7403`, tertinggi di antara
seluruh konfigurasi. Precision juga meningkat menjadi `0.8586`. Hasil tersebut
menunjukkan bahwa variasi ketajaman membantu model mengenali pothole pada test
set, termasuk ketika detail tekstur tidak sepenuhnya tajam.

### 14.3 Brightness

B meningkatkan precision menjadi `0.8861` dan F1 menjadi `0.6830`. Peningkatan
recall lebih kecil dibandingkan G atau R. Brightness terutama memperbaiki
ketepatan prediksi positif dan kualitas lokalisasi, ditunjukkan oleh mean
matched IoU `0.7544`.

### 14.4 Rotation dan Gaussian blur

RG menghasilkan F1 test `0.6771`. Nilai ini lebih tinggi daripada C0, tetapi
lebih rendah daripada G. Penggabungan rotation dan blur tidak menghasilkan
peningkatan aditif pada konfigurasi ini.

### 14.5 Rotation dan brightness

RB menghasilkan F1 validation tertinggi (`0.7628`) serta precision test yang
tinggi (`0.9334`). F1 test mencapai `0.7089`. Konfigurasi ini menjadi kandidat
terkuat apabila aturan pemilihan konfigurasi didasarkan pada F1 validation.

### 14.6 Gaussian blur dan brightness

GB menghasilkan mean matched IoU tertinggi (`0.7728`), recall `0.6250`, dan F1
`0.7066`. Kombinasi ini memberikan bounding box paling presisi di antara
prediksi yang berhasil dicocokkan, tetapi bukan F1 tertinggi.

### 14.7 Rotation, Gaussian blur, dan brightness

RGB menghasilkan precision test tertinggi (`0.9442`), F1 test `0.7367`, dan
mean matched IoU `0.7617`. Precision yang tinggi menunjukkan bahwa prediksi
positif model sangat jarang salah. Namun, recall RGB (`0.6040`) lebih rendah
daripada G (`0.6506`).

## 15. Analisis leave-one-factor-out dari RGB

Analisis ini membandingkan RGB dengan konfigurasi yang menghilangkan tepat satu
faktor.

| Faktor yang ditambahkan ke konfigurasi dua faktor | Pembanding | Perubahan F1 validation | Perubahan F1 test |
| --- | --- | ---: | ---: |
| Rotation | GB → RGB | +0.0101 | +0.0301 |
| Gaussian blur | RB → RGB | −0.0794 | +0.0278 |
| Brightness | RG → RGB | −0.0147 | **+0.0596** |

Dalam konteks konfigurasi lengkap, brightness memberikan peningkatan F1 test
terbesar. Gaussian blur dan brightness menurunkan F1 validation relatif
terhadap konfigurasi dua faktor pembandingnya, tetapi meningkatkan F1 test.
Perbedaan arah ini menunjukkan bahwa pemeringkatan konfigurasi tidak selalu
sama pada validation dan test.

## 16. Pemilihan konfigurasi

Pemilihan checkpoint di dalam setiap konfigurasi telah dilakukan secara benar
menggunakan F1 validation. Jika konfigurasi akhir juga harus dipilih hanya dari
validation, maka RB merupakan pilihan utama karena menghasilkan F1 validation
tertinggi, yaitu `0.7628`.

G menghasilkan F1 test tertinggi, tetapi test tidak seharusnya menjadi satu-
satunya dasar pemilihan konfigurasi. Hasil test digunakan untuk menganalisis
perilaku setiap faktor setelah checkpoint-nya ditentukan dari validation.

Tidak terdapat satu konfigurasi yang unggul pada seluruh tujuan:

| Tujuan | Konfigurasi | Nilai |
| --- | --- | ---: |
| F1 validation tertinggi | RB | 0.7628 |
| Precision test tertinggi | RGB | 0.9442 |
| Recall test tertinggi | G | 0.6506 |
| F1 test tertinggi | G | 0.7403 |
| Mean matched IoU tertinggi | GB | 0.7728 |

## 17. Keterbatasan eksperimen

1. Dataset berukuran kecil, terutama validation yang hanya berisi 21 gambar dan
   test yang hanya berisi 21 gambar.
2. Setiap konfigurasi hanya dijalankan menggunakan satu seed. Variasi akibat
   inisialisasi, urutan batch, dan proses optimasi belum diestimasi melalui
   pengulangan independen.
3. Probabilitas mixed rotation `60/20/20` merupakan asumsi eksperimen karena
   referensi tidak menyajikan probabilitas terperinci.
4. Transformasi dibuat secara sintetis dan belum mencakup seluruh kondisi
   lapangan, seperti hujan, bayangan ekstrem, malam hari, occlusion, dan motion
   blur dengan variasi kecepatan.
5. Seluruh konfigurasi dibandingkan menggunakan test set yang sama. Oleh karena
   itu, pemeringkatan berdasarkan test harus diperlakukan sebagai analisis
   eksploratif, bukan satu-satunya dasar pemilihan model.
6. Mean matched IoU hanya mengukur pasangan true positive dan tidak secara
   langsung memperhitungkan false positive atau false negative.
7. Studi hanya menggunakan YOLO11n sehingga interaksi antara augmentasi dan
   ukuran atau arsitektur model lain belum diketahui.
8. RGB menggunakan hasil eksperimen terdahulu pada GPU dengan tipe yang sama,
   sedangkan tujuh konfigurasi lain dilatih pada GPU `0`. Seluruh parameter
   model, seed, dataset varian, dan konfigurasi training tetap identik.

## 18. Kesimpulan

Studi ablasi menunjukkan bahwa rotation, Gaussian blur, dan brightness memiliki
kontribusi yang berbeda terhadap performa deteksi pothole. Seluruh konfigurasi
augmentasi meningkatkan F1 test dibandingkan kontrol C0, sehingga variasi
visual memberikan manfaat di luar efek pengulangan data.

Gaussian blur merupakan transformasi individual dengan peningkatan F1 test
terbesar, yaitu dari `0.5953` pada C0 menjadi `0.7403`. Brightness memberikan
efek positif yang relatif konsisten dan menjadi faktor dengan kontribusi
terbesar ketika ditambahkan pada kombinasi lengkap. Rotation meningkatkan
recall dan memberikan efek utama terbesar pada F1 validation, tetapi efek
rata-ratanya terhadap F1 test lebih kecil.

Penggabungan transformasi tidak selalu bersifat aditif. G menghasilkan F1 test
sedikit lebih tinggi daripada RGB, sedangkan RB menjadi konfigurasi terbaik
berdasarkan F1 validation. RGB tetap memberikan precision tertinggi serta F1
test yang sangat dekat dengan G. GB memberikan kualitas lokalisasi terbaik
berdasarkan mean matched IoU.

Secara metodologis, RB merupakan konfigurasi yang dipilih apabila keputusan
didasarkan secara ketat pada validation. Hasil G, RGB, dan GB tetap penting
untuk menjelaskan bahwa konfigurasi optimal bergantung pada tujuan evaluasi:
keseimbangan precision–recall, minimisasi false positive, kemampuan menemukan
objek, atau ketepatan lokalisasi bounding box.

## 19. Artefak penelitian

| Artefak | Lokasi |
| --- | --- |
| Script studi ablasi | `run_ablation_experiment.py` |
| Dataset konfigurasi | `dataset/ablation/` |
| Cache varian transformasi | `dataset/ablation/_variant_cache/` |
| Manifest transformasi | `dataset/ablation/_variant_cache/variant_manifest.json` |
| Log eksperimen | `logs/ablation_retry.log` |
| Ringkasan JSON | `runs/ablation_study_retry/ablation_summary.json` |
| Ringkasan CSV | `runs/ablation_study_retry/ablation_summary.csv` |
| Model C0 | `runs/ablation_study_retry/ablation_c0/weights/best_f1.pt` |
| Model R | `runs/ablation_study_retry/ablation_r/weights/best_f1.pt` |
| Model G | `runs/ablation_study_retry/ablation_g/weights/best_f1.pt` |
| Model B | `runs/ablation_study_retry/ablation_b/weights/best_f1.pt` |
| Model RG | `runs/ablation_study_retry/ablation_rg/weights/best_f1.pt` |
| Model RB | `runs/ablation_study_retry/ablation_rb/weights/best_f1.pt` |
| Model GB | `runs/ablation_study_retry/ablation_gb/weights/best_f1.pt` |
| Model RGB | `runs/detect/runs/comparative_mixed_rotation/augmented_job/augmented_mixed_rotation/weights/best_f1.pt` |

