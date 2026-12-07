# Eksperimen ketiga: augmentasi pada semua bagian dataset

Eksperimen ini menghasilkan setiap gambar asli beserta tiga turunannya: mixed rotation (60% sudut -15 sampai +15 derajat, 20% 90 derajat searah jarum jam, 20% 90 derajat berlawanan arah), Gaussian blur 3x3 atau 5x5, dan brightness dengan faktor 0,85 sampai 1,15, mengikuti profil eksperimen mixed rotation sebelumnya. Bounding box rotasi ikut diubah. Seed default 42 dan augmentasi online saat training dimatikan seperti eksperimen komparatif sebelumnya.

Pembagian sumber menggunakan split `dataset/original` yang sudah ada: semua turunan suatu gambar masuk ke split yang sama dengan gambar asalnya. Secara hasil ini setara dengan membuat semua turunan terlebih dahulu lalu membagi berdasarkan kelompok gambar sumber menggunakan penugasan split lama. Ini bukan pembagian ulang acak. Tujuannya mencegah gambar asli dan versi augmentasinya tersebar antara train dan test, serta mempertahankan sumber test yang sama dengan eksperimen sebelumnya. Dataset asli tidak diubah.

| Split | Sumber | Asli + augmentasi |
| --- | ---: | ---: |
| Train | 99 | 396 |
| Validasi | 21 | 84 |
| Test | 21 | 84 |

Aktifkan environment yang sebelumnya digunakan untuk menjalankan `run_comparative_experiment.py` (memerlukan Python, ultralytics, torch, opencv-python, numpy, dan PyYAML). Dari direktori proyek:

```bash
# Buat dataset saja dan periksa manifest
python run_all_splits_experiment.py --prepare-only

# Training 100 epoch, validasi setiap epoch, dan evaluasi test
python run_all_splits_experiment.py --device 0
```

Untuk uji fungsi singkat tanpa GPU, dapat gunakan `python run_all_splits_experiment.py --epochs 1 --batch 2 --device cpu --workers 0`; gunakan project berbeda dengan `--project` agar hasil uji tidak tercampur dengan hasil utama. Untuk feature extraction gunakan `--freeze 23` hanya apabila eksperimen pembanding juga memakai pengaturan yang sama.

Dataset dan rincian sumber/parameter tersimpan di `dataset/augmented/all_splits_grouped/`, termasuk `data.yaml` dan `augmentation_manifest.json`. Dataset yang sudah ada digunakan kembali dan seed yang berbeda ditolak; untuk membuat ulang, pindahkan atau hapus folder hasil tersebut secara manual setelah memeriksa isinya. Model dipilih berdasarkan F1 validasi terbaik, lalu dievaluasi pada test campuran. Ringkasan berada di `runs/all_splits_grouped/comparison_summary.json`; lokasi run dan checkpoint tercantum di sana.

Perbandingan skor test campuran eksperimen ini dengan skor baseline pada test asli harus dijelaskan sebagai evaluasi pada distribusi berbeda, bukan perbandingan langsung yang hanya mengubah training. Untuk membandingkan kemampuan generalisasi secara adil, evaluasi ketiga model juga pada test asli yang sama. Gambar berdekatan dari video yang sama bisa tetap berada di split berbeda pada dataset sumber; pengelompokan berdasarkan identitas gambar di sini tidak menghilangkan kemungkinan kemiripan antar-frame tersebut.
