# Prediksi Performa Akademik Siswa dengan Graph Convolutional Network

Proyek Graf Sains Data, S1 Sains Data, Universitas Negeri Surabaya (kelas 2023C).

Setiap siswa direpresentasikan sebagai simpul dalam graf, dan siswa yang memiliki karakteristik serupa dihubungkan oleh busur. Graph Convolutional Network (GCN) kemudian memprediksi nilai akhir matematika siswa (G3) sebagai permasalahan node regression.

## Pertanyaan penelitian
1. Bagaimana Graph Neural Network dapat memanfaatkan hubungan kemiripan karakteristik dan kebiasaan belajar antarsiswa untuk memprediksi nilai akhir siswa (G3)?
2. Apakah siswa yang memiliki kemiripan karakteristik dan kebiasaan belajar cenderung memiliki nilai akhir yang serupa?

## Dataset
UCI Student Performance, file `student-mat.csv`: 395 siswa, 33 atribut, target G3 (skala 0–20).
Sumber: https://archive.ics.uci.edu/dataset/320/student+performance (DOI: 10.24432/C5TG7T).

Sesuai revisi dosen, nilai periode 1 (G1) dan periode 2 (G2) dipakai sebagai fitur input. Hanya G3 yang dikeluarkan dari fitur.

## Metode (konfigurasi final)
1. Pembagian data 80:20 secara stratifikasi berdasarkan kelompok G3, lalu data latih dibagi lagi menjadi 252 latih internal dan 64 validasi. Total: 252 latih, 64 validasi, 79 uji.
2. Seleksi fitur dengan Mutual Information yang dihitung hanya pada 252 data latih internal, dari 32 fitur kandidat (termasuk G1 dan G2). Dipakai seluruh fitur dengan skor MI > 0 (21 fitur).
3. Kemiripan antarsiswa dihitung dengan Weighted Gower Similarity, dengan bobot fitur dari skor MI. G2 (0,508) dan G1 (0,268) memiliki bobot terbesar.
4. Graf K-Nearest Neighbors (K = 3, 5, 10), tidak berarah dan berbobot, tanpa threshold kemiripan.
5. Fitur simpul: 21 fitur terpilih (numerik distandardisasi, kategorikal one-hot), 38 dimensi.
6. GCN 2 layer (input → 32 → 32) + Linear(32, 1), loss MSE, optimizer Adam, early stopping (patience 30).
7. Hyperparameter tuning (grid search) untuk learning rate {0,01; 0,005; 0,001}, weight decay {5e-4; 5e-3} dan dropout {0,3; 0,5}, dipilih berdasarkan rata-rata MAE validasi.
8. Evaluasi pada data uji dengan MAE dan RMSE (rata-rata 5 seed).

## Hasil

### Konfigurasi terbaik hasil tuning

| K | Learning rate | Weight decay | Dropout | Val MAE | Test MAE (± std) | Test RMSE |
|---|---|---|---|---|---|---|
| 3 | 0,01 | 5e-3 | 0,5 | 1,485 | 1,472 (± 0,065) | 2,158 |
| 5 | 0,01 | 5e-3 | 0,5 | 1,414 | 1,274 (± 0,059) | 2,015 |
| 10 | 0,005 | 5e-3 | 0,3 | 1,330 | 1,514 (± 0,062) | 2,271 |

K = 10 memiliki MAE validasi terendah sehingga dipilih sebagai konfigurasi final. Sebagai acuan, standar deviasi G3 adalah 4,58.

### Perbandingan dengan model tanpa G1 dan G2

| K | Test MAE tanpa G1, G2 | Test MAE dengan G1, G2 | Test RMSE tanpa G1, G2 | Test RMSE dengan G1, G2 |
|---|---|---|---|---|
| 3 | 3,335 | 1,472 | 4,399 | 2,158 |
| 5 | 3,375 | 1,274 | 4,438 | 2,015 |
| 10 | 3,268 | 1,514 | 4,342 | 2,271 |

### Struktur dan homofili graf (ENA)

| K | Busur | Density | Clustering | Moran's I | Assortativity | Heterophily rate |
|---|---|---|---|---|---|---|
| 3 | 835 | 0,0107 | 0,300 | 0,798 | 0,827 | 23,4% |
| 5 | 1.349 | 0,0173 | 0,321 | 0,789 | 0,817 | 24,9% |
| 10 | 2.618 | 0,0336 | 0,403 | 0,756 | 0,804 | 25,4% |

Homofili G3 kuat dan signifikan (p = 0,001); sebagai pembanding, pasangan siswa acak memiliki heterophily rate 66,9%. Homofili ini terutama berasal dari bobot G1 dan G2 pada Gower Similarity. Graf terdiri atas 2 komponen: 382 siswa dan 13 siswa yang seluruhnya memiliki G2 = 0 dan G3 = 0.

## Struktur repositori

| File | Isi |
|---|---|
| `03_gcn_prediksi_g3_G1G2.ipynb` | **Model final**: load data, EDA, preprocessing, seleksi fitur, Gower, graf KNN, GCN, tuning, evaluasi, perbandingan dengan model tanpa G1 dan G2 |
| `04_ena_graf_G1G2.ipynb` | **ENA final**: sparsity, centrality, homofili |
| `01_gcn_prediksi_g3.ipynb` | Pembanding: model yang sama tanpa G1 dan G2 (19 fitur) |
| `02_ena_graf.ipynb` | Pembanding: ENA graf tanpa G1 dan G2 |
| `student-mat.csv` | Dataset |
| `student.txt` | Deskripsi atribut dataset |
| `requirements.txt` | Versi library |
| `hasil/` | Hasil tuning (CSV) dan gambar (PNG); file berakhiran `_G1G2` adalah hasil model final |

Branch `tuning` berisi perbandingan empat opsi seleksi fitur (A–D) tanpa G1 dan G2. Opsi D (MI dihitung hanya pada data latih internal, semua fitur MI > 0) dipilih dan menjadi dasar model final.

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
