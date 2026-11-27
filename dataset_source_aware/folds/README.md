# Conservative grouped 3-fold design

Fold ini menggunakan kelompok sumber sementara karena provenance rekaman asli
tidak tersedia. Tidak ada kelompok sementara yang terpecah antara training dan
validation dalam fold yang sama. Ukuran fold tidak sama karena `video_vid8`
sendiri memuat 65 gambar dan tidak dipecah untuk mengurangi risiko leakage.

Lihat `fold_design.json`, `group_assignment.csv`, dan `fold_N/fold_manifest.json`.
