# Laporan tiga eksperimen, overfitting, dan studi ablasi

## Status hasil

Ketiga eksperimen full fine-tuning telah selesai, termasuk validasi dan test. Seluruh checkpoint juga dievaluasi ulang pada test asli dan test campuran yang sama. Laporan ini memakai eksperimen augmented **mixed rotation** sebagai eksperimen kedua karena itulah konfigurasi yang dipakai pada `FINE_TUNING_REPORT.md` dan sebagai RGB pada studi ablasi; ada juga run augmented lain dengan parameter berbeda di proyek.

## Desain eksperimen

| Eksperimen | Data training | Data validasi | Data test | Status |
| --- | --- | --- | --- | --- |
| 1. Baseline | 99 gambar asli | 21 gambar asli | 21 gambar asli | Selesai |
| 2. Augmentasi train | 99 gambar asli dan 297 variasi; total 396 | 21 gambar asli | 21 gambar asli | Selesai |
| 3. Augmentasi semua split | 396 gambar | 84 gambar | 84 gambar | Selesai |

Sumber dataset berjumlah 141 gambar, satu kelas pothole. Eksperimen 2 menggunakan satu salinan mixed rotation, blur Gaussian 3x3/5x5, dan brightness dengan faktor 0,85–1,15 untuk setiap gambar train. Mixed rotation menggunakan peluang 60% rotasi -15° sampai +15°, 20% rotasi 90° searah jarum jam, dan 20% berlawanan arah. Eksperimen 3 menggunakan profil yang sama untuk sumber train, validasi, dan test.

Eksperimen 3 mempertahankan penugasan split sumber yang sudah ada. Membuat semua variasi lalu membagi berdasarkan kelompok gambar sumber dengan penugasan ini setara dengan membuat variasi di setiap split; ini bukan pembagian ulang acak. Seluruh turunan sebuah gambar ditempatkan bersama gambar asalnya supaya tidak bocor antar-split. Split sumber yang sudah ada tetap mungkin mengandung frame video yang berdekatan; pengelompokan berdasarkan video/sesi diperlukan untuk menguji generalisasi pada video atau lokasi baru.

Ketiga eksperimen menggunakan YOLO11n pretrained, full fine-tuning, 100 epoch, image size 640, batch 16 dan seed 42. Augmentasi online dinonaktifkan. Checkpoint dipilih berdasarkan F1 validasi tertinggi, bukan test.

## Hasil validasi dan test

| Eksperimen | Epoch terpilih | F1 validasi | Precision test | Recall test | F1 test | Mean matched IoU test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline | 46 | 0,5257 | 0,7084 | 0,4339 | 0,5382 | 0,7147 |
| 2. Augmentasi train mixed rotation | 77 | 0,6835 | 0,9442 | 0,6040 | 0,7367 | 0,7617 |
| 3. Augmentasi semua split | 35 | 0,6828 | 0,9032 | 0,5982 | 0,7197 | 0,7500 |

Eksperimen 2 naik 0,1985 poin F1 test dibanding baseline, atau sekitar 36,9% secara relatif. Keduanya diuji pada 21 gambar test asli yang sama. Recall 0,6040 masih menunjukkan sebagian objek terlewat. Mean matched IoU hanya merangkum pasangan prediksi dan ground truth yang berhasil dicocokkan pada IoU minimal 0,50; nilai ini tidak menghitung objek yang terlewat.

Angka eksperimen 1 dan 2 pada tabel di atas berasal dari evaluasi lama pada test asli; angka eksperimen 3 berasal dari test campuran. Karena test-nya berbeda, angka tersebut tidak boleh langsung dibandingkan. Eksperimen 3 juga menggunakan validasi campuran untuk memilih checkpoint, sedangkan eksperimen 1 dan 2 memakai validasi asli.

### Evaluasi ulang pada test yang sama

Ketiga checkpoint dievaluasi ulang dalam environment yang sama, tanpa melatih ulang. Test asli terdiri dari 21 gambar dan 56 anotasi; test campuran terdiri dari 84 gambar dan 224 anotasi hasil empat versi dari 21 sumber yang sama.

| Model | Test | Precision | Recall | F1 | mAP50 | Mean matched IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Asli | 0,7095 | 0,4363 | 0,5404 | 0,5080 | 0,7146 |
| Augmentasi train | Asli | 0,9441 | 0,6037 | 0,7364 | 0,6458 | 0,7617 |
| Augmentasi semua split | Asli | 0,9473 | 0,6425 | 0,7657 | 0,7223 | 0,7520 |
| Baseline | Campuran | 0,5829 | 0,3795 | 0,4597 | 0,4088 | 0,7129 |
| Augmentasi train | Campuran | 0,8675 | 0,5262 | 0,6551 | 0,5848 | 0,7561 |
| Augmentasi semua split | Campuran | 0,9032 | 0,5982 | 0,7197 | 0,6481 | 0,7500 |

F1 eksperimen 3 lebih tinggi daripada eksperimen 2 sebesar 0,0293 pada test asli dan 0,0647 pada test campuran dalam run ini. Namun, training pada eksperimen 2 dan 3 sama-sama menggunakan profil augmentasi train; split validasi, epoch terpilih, hardware, dan versi PyTorch berbeda. Hasil ini tidak membuktikan bahwa mengaugmentasi test meningkatkan model atau bahwa perubahan validasi sendirian menyebabkan selisih. Perbedaan kecil antara evaluasi ulang dan ringkasan lama terjadi pada environment evaluasi yang berbeda. Delapan puluh empat gambar test campuran bukan 84 sumber independen, karena setiap empat gambar berasal dari satu sumber. Performa rata-rata campuran juga tidak otomatis menunjukkan performa pada setiap jenis transformasi.

## Analisis overfitting

Overfitting adalah kondisi ketika model makin menyesuaikan data training tetapi kemampuan pada data yang tidak dilatih tidak membaik atau menurun. Indikasi diperiksa dengan tren loss training, loss validasi, dan F1 validasi; epoch F1 terbaik yang muncul sebelum akhir training saja tidak membuktikan overfitting.

| Eksperimen | Periode | Train box loss awal → akhir | Val box loss awal → akhir | F1 validasi awal → akhir | Interpretasi |
| --- | --- | ---: | ---: | ---: | --- |
| Baseline | epoch 46 → 100 | 0,5626 → 0,1787 | 2,3566 → 2,6411 | 0,5257 → 0,4611 | Ada indikasi overfitting setelah epoch terbaik: training loss turun, val loss naik, F1 turun. |
| Augmentasi train | epoch 77 → 100 | 0,0788 → 0,0442 | 1,8744 → 1,8771 | 0,6835 → 0,6505 | Ada indikasi penurunan generalisasi setelah epoch terbaik; kenaikan val box loss sangat kecil, sehingga kesimpulan lebih lemah dan dapat dipengaruhi fluktuasi data validasi kecil. |
| Semua split | Belum tersedia | — | — | — | Belum dapat dinilai. |

Nilai F1 dihitung dari precision dan recall yang dicatat di setiap epoch; gunakan `results.csv` untuk memeriksa seluruh kurva, bukan hanya dua titik. Loss train dan validasi dihitung pada dataset berbeda dan tidak dapat disamakan secara langsung dengan metrik deteksi. Pemilihan `best_f1.pt` menghindari penggunaan otomatis epoch terakhir, tetapi tidak menghilangkan risiko overfitting pada data validasi setelah banyak percobaan dan pemilihan model.

## Studi ablasi

Studi ablasi yang sudah tersedia menggunakan dataset validasi dan test asli, bukan validasi/test campuran pada eksperimen 3. R = mixed rotation, G = Gaussian blur, B = brightness. Setiap konfigurasi memiliki 396 entri training: slot transformasi yang dimatikan diganti salinan asli. C0 adalah kontrol tanpa perubahan piksel dengan 396 entri, sehingga perbandingan dengan C0 mengendalikan jumlah entri dan langkah optimasi lebih baik daripada perbandingan terhadap baseline 99 entri.

| Konfigurasi | F1 validasi | F1 test | Selisih F1 test terhadap C0 |
| --- | ---: | ---: | ---: |
| C0 | 0,6161 | 0,5953 | — |
| R | 0,7129 | 0,6489 | +0,0536 |
| G | 0,6623 | 0,7403 | +0,1450 |
| B | 0,6678 | 0,6830 | +0,0877 |
| RG | 0,6982 | 0,6771 | +0,0818 |
| RB | 0,7628 | 0,7089 | +0,1136 |
| GB | 0,6733 | 0,7066 | +0,1114 |
| RGB | 0,6835 | 0,7367 | +0,1414 |

RB memiliki F1 validasi tertinggi, sedangkan G memiliki F1 test tertinggi. Jika memilih konfigurasi untuk digunakan, aturan pemilihan seharusnya ditentukan menggunakan validasi, sehingga RB merupakan pilihan berdasarkan F1 validasi; penggunaan test untuk memilih G akan membuat test tidak lagi independen untuk penilaian akhir. RGB adalah run eksperimen 2 yang digunakan kembali sebagai pembanding, sedangkan tujuh konfigurasi lain dilatih sebagai ablasi.

Efek utama rata-rata terhadap F1 test adalah R +0,0116, G +0,0562, dan B +0,0434. Efek tersebut dihitung dengan membandingkan rerata empat konfigurasi faktor aktif dengan rerata empat konfigurasi faktor tidak aktif. Ini bukan berarti setiap penambahan transformasi pasti meningkatkan skor: misalnya G sendiri (0,7403) lebih tinggi daripada RG (0,6771). Nilai test kecil, hanya satu seed, dan semua konfigurasi sudah dilihat pada test, sehingga peringkat serta interaksi belum dapat dianggap stabil atau signifikan. Ablasi ini tidak memisahkan dampak augmentasi data validasi/test pada eksperimen 3.

## Sumber artefak dan langkah yang masih diperlukan

- Baseline: `runs/comparative_f1/baseline_job/comparison_summary.json` dan `runs/detect/runs/comparative_f1/baseline_job/baseline/results.csv`.
- Augmentasi train: `runs/comparative_mixed_rotation/augmented_job/comparison_summary.json` dan `runs/detect/runs/comparative_mixed_rotation/augmented_job/augmented_mixed_rotation/results.csv`.
- Ablasi: `runs/ablation_study_retry/ablation_summary.json` dan `report/ABLATION_STUDY_REPORT.md`.
- Eksperimen 3: `runs/all_splits_grouped/comparison_summary.json`, `runs/all_splits_grouped/all_splits_grouped-2/results.csv`, dan checkpoint `runs/all_splits_grouped/all_splits_grouped-2/weights/best_f1.pt`.
- Evaluasi test bersama: `runs/all_splits_grouped/common_test_summary.json`, dibuat oleh `evaluate_common_test.py`.

Eksperimen 3 dijalankan dengan Ultralytics 8.4.215, Python 3.11, PyTorch 2.14.0+cu126 dan GPU RTX 3050 4 GB, sedangkan eksperimen 2 menggunakan Python 3.12, PyTorch 2.15.0+cu132 dan RTX 3060. Perbedaan perangkat dan versi membatasi kesimpulan sebab-akibat. Model-model dipilih pada satu split dan satu seed; ulangan dengan beberapa seed dan pengujian pada video/lokasi yang benar-benar baru diperlukan untuk mengukur kestabilan. Test yang sudah dipakai untuk membandingkan banyak konfigurasi tidak lagi sepenuhnya independen sebagai evaluasi akhir pemilihan konfigurasi.

Tidak ditemukan file gambar yang identik antar-split sumber berdasarkan SHA-256; ini tidak menyingkirkan kemiripan antar-frame atau duplikat yang telah diubah ukurannya/dikompresi.
