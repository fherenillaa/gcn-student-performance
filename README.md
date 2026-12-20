# Prediksi Performa Akademik Siswa dengan Graph Convolutional Network

Proyek Graf Sains Data, S1 Sains Data, Universitas Negeri Surabaya (kelas 2023C).
Fherenilla Anandianus (23031554205)
Raden Roro Azahra Tzitziliani Foulin (23031554003)
Fardaniyah Hazhiratul Dzauq (23031554045)
Novanna Zahrah Zahrani (23031554141) 

Setiap siswa direpresentasikan sebagai simpul dalam graf, dan siswa yang memiliki karakteristik serta kebiasaan belajar serupa dihubungkan oleh busur. Graph Convolutional Network (GCN) kemudian memprediksi nilai akhir matematika siswa (G3) sebagai permasalahan node regression.

## Pertanyaan penelitian
1. Bagaimana Graph Neural Network dapat memanfaatkan hubungan kemiripan karakteristik dan kebiasaan belajar antarsiswa untuk memprediksi nilai akhir siswa (G3)?
2. Apakah siswa yang memiliki kemiripan karakteristik dan kebiasaan belajar cenderung memiliki nilai akhir yang serupa?

## Dataset
UCI Student Performance, file `student-mat.csv`: 395 siswa, 33 atribut, target G3 (skala 0–20).
Sumber: https://archive.ics.uci.edu/dataset/320/student+performance (DOI: 10.24432/C5TG7T).
G1 dan G2 tidak digunakan agar prediksi tidak bergantung pada nilai periode sebelumnya.

## Metode 
1. Pembagian data 80:20 secara stratifikasi berdasarkan kelompok G3, lalu data latih dibagi lagi menjadi 252 latih internal dan 64 validasi. Total: 252 latih, 64 validasi, 79 uji.
2. Seleksi fitur dengan Mutual Information yang dihitung hanya pada 252 data latih internal. Dipakai seluruh fitur dengan skor MI > 0 (19 fitur).
3. Kemiripan antarsiswa dihitung dengan Weighted Gower Similarity, dengan bobot fitur dari skor MI.
4. Graf K-Nearest Neighbors (K = 3, 5, 10), tidak berarah dan berbobot, tanpa threshold kemiripan.
5. GCN 2 layer (input → 32 → 32) + Linear(32, 1), loss MSE, optimizer Adam, early stopping (patience 30).
6. Hyperparameter tuning (grid search) untuk learning rate {0,01; 0,005; 0,001}, weight decay {5e-4; 5e-3} dan dropout {0,3; 0,5}, dipilih berdasarkan rata-rata MAE validasi.
7. Evaluasi pada data uji dengan MAE dan RMSE (rata-rata 5 seed).

## Hasil

### Konfigurasi terbaik hasil tuning

| K | Learning rate | Weight decay | Dropout | Val MAE | Test MAE (± std) | Test RMSE |
|---|---|---|---|---|---|---|
| 3 | 0,01 | 5e-4 | 0,3 | 3,405 | 3,335 (± 0,066) | 4,399 |
| 5 | 0,005 | 5e-4 | 0,3 | 3,305 | 3,375 (± 0,029) | 4,438 |
| 10 | 0,005 | 5e-4 | 0,3 | 3,435 | 3,268 (± 0,040) | 4,342 |

K = 5 memiliki MAE validasi terendah. Sebagai acuan, standar deviasi G3 adalah 4,58.

### Homofili graf (ENA)

| K | Busur | Moran's I | Assortativity | Heterophily rate |
|---|---|---|---|---|
| 3 | 867 | 0,183 | 0,185 | 61,1% |
| 5 | 1.427 | 0,157 | 0,156 | 62,1% |
| 10 | 2.822 | 0,142 | 0,144 | 61,5% |

Homofili G3 positif dan signifikan (p = 0,001), tetapi lemah: sekitar 61–62% busur menghubungkan siswa dari kelompok G3 berbeda, mendekati kondisi acak (66,9%).

## Struktur repositori

| File | Isi |
|---|---|
| `01_gcn_prediksi_g3.ipynb` | Pipeline lengkap: load data, EDA, preprocessing, seleksi fitur, Gower, graf KNN, GCN, tuning, evaluasi |
| `02_ena_graf.ipynb` | Exploratory Network Analysis: sparsity, centrality, homofili |
| `student-mat.csv` | Dataset |
| `student.txt` | Deskripsi atribut dataset |
| `requirements.txt` | Versi library |
| `hasil/` | Hasil tuning (CSV) dan gambar (PNG) |

Branch `tuning` berisi perbandingan empat opsi seleksi fitur (A–D). Opsi D dipilih karena memiliki MAE validasi terbaik di antara opsi yang tidak memakai data validasi saat seleksi fitur.

## Cara menjalankan
1. Gunakan Python 3.11.
2. Pasang library: `pip install -r requirements.txt`
3. Pastikan `student-mat.csv` berada di folder yang sama dengan notebook.
4. Buka notebook di VS Code atau Jupyter (CPU), lalu jalankan **Restart → Run All**.

Hasil resmi adalah output yang tersimpan di notebook. Menjalankan ulang di komputer atau versi library lain dapat menghasilkan angka yang sedikit berbeda.

## Anggota
- Fherenilla Anandianus (23031554205), ketua
- Raden Roro Azahra Tzitziliani Foulin (23031554003)
- Fardaniyah Hazhiratul Dzauq (23031554045)
- Novanna Zahrah Zahrani (23031554141)
