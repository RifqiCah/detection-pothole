# Source-aware pothole dataset

Folder ini disiapkan untuk membangun pembagian data yang mencegah frame dari
sumber pengambilan yang sama tersebar pada training, validation, dan test.
Dataset asli di `dataset/` dan seluruh hasil eksperimen lama tidak diubah.

## Status

Folder ini masih berada pada tahap audit sumber, belum boleh digunakan untuk
training. Periksa `audit/source_manifest.csv`,
`audit/manual_review_required.csv`, `audit/current_source_overlap.csv`,
`audit/raw_name_collisions.csv`, dan `audit/audit_summary.json`.

## Aturan split berikutnya

1. Konfirmasi kelompok `video_vid7`, `video_vid8`, `video_vid10`, dan
   `video_vid11` dari sumber rekaman asli.
2. Petakan semua `frame_*` ke video atau sesi pengambilannya.
3. Kelompokkan WhatsApp berdasarkan sesi/lokasi pengambilan yang sebenarnya.
4. Buat grouped split atau grouped cross-validation dari gambar asli.
5. Lakukan augmentasi hanya setelah training images suatu fold ditetapkan.
6. Pastikan irisan source group antara train, validation, dan test kosong.

Folder `all/` merupakan salinan penuh sehingga independen dari `dataset/`.
Folder `folds/` sekarang memuat desain grouped 3-fold konservatif dari
`run_grouped_cv_experiment.py`. Desain tersebut mengurangi leakage, tetapi tidak
dapat membuktikan independensi sumber karena provenance asli tidak tersedia.
