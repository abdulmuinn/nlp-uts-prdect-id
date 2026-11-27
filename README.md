# Customer Emotion Classification - UTS NLP

Kami disini membandingkan TF-IDF + Logistic Regression dengan LSTM untuk mengklasifikasikan emosi pada ulasan produk berbahasa Indonesia. RNN tambahan dan IndoBERT untuk UAS masih berupa usulan.

## Status
Phase 3: audit data awal. Belum ada model yang dilatih, split final, atau hasil evaluasi. Persetujuan dosen diasumsikan untuk perencanaan; bukti resmi dan izin pengumpulan data dari platform asal belum terkonfirmasi. Jangan melanjutkan eksperimen nyata sebelum status tersebut jelas.

## Menjalankan proyek (Windows CMD)
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name prdect-nlp --display-name "Python (PRDECT NLP)"
```
Buka folder di VS Code atau editor pilihan. Unduh dataset dari sumber pada `references/DATASET.md`, letakkan file `PRDECT-ID Dataset.csv` di `data/raw/`, lalu jalankan `notebooks/01_data_understanding.ipynb` dari awal menggunakan kernel tersebut. Notebook mencari root proyek dari folder kerja saat ini. Versi Python yang digunakan untuk uji awal: 3.13.5. Tidak ada seed training karena training belum dimulai.

## Instalasi PyTorch

Pilih instalasi sesuai perangkat masing-masing.

### GPU NVIDIA (CUDA 12.6)

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

### CPU (Tanpa GPU NVIDIA)

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

### Verifikasi perangkat

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Notebook otomatis menggunakan GPU apabila CUDA tersedia. Jika tidak, notebook menggunakan CPU.

Jika muncul WinError 4551 pada Windows, periksa Windows Security dan log Code Integrity. Gunakan distribusi PyTorch resmi. WSL2 dapat menjadi alternatif apabila kebijakan keamanan Windows memblokir DLL.

## Environment Eksperimen

- Python 3.13.9
- Scikit-learn 1.8.0
- PyTorch 2.11.0+cu126
- NVIDIA GeForce RTX 3060 Laptop GPU
- Random seed: 42

## Hasil Eksperimen Validation

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority Dummy | 33.33% | 10.00% |
| TF-IDF Unigram + LR | 59.95% | 52.46% |
| TF-IDF Unigram + Bigram + LR | 58.81% | 48.66% |
| RNN | 53.36% | 47.36% |
| LSTM | 57.79% | 52.55% |

LSTM memperoleh macro-F1 validation tertinggi, tetapi selisihnya dengan TF-IDF sangat kecil. TF-IDF masih memperoleh accuracy yang lebih tinggi. Kedua pendekatan akan dibandingkan kembali menggunakan test set yang sama.

## Temuan awal
CSV memiliki 5.400 baris dan 11 kolom. Ada 27 kelompok teks dengan label emosi berbeda setelah normalisasi ringan. Kolom Sentiment berkaitan langsung dengan kelompok emosi, sehingga tidak digunakan sebagai fitur. Near-duplicate diperiksa secara heuristik, bukan keputusan otomatis. Lihat notebook untuk bukti dan rencana tindak lanjut.

## Git dan kolaborasi
Repository lokal sudah diinisialisasi pada branch main dengan commit awal. Atur identitas Git masing-masing sebelum commit pekerjaan. Buat repository private kosong di GitHub, tambahkan remote origin, lalu push main. 