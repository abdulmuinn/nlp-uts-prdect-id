# Klasifikasi Emosi Ulasan Produk — UTS NLP

**Kelompok 01 | Universitas Cakrawala | Natural Language Processing**

Proyek ini membandingkan TF-IDF + Logistic Regression, Recurrent Neural Network (RNN), dan Long Short-Term Memory (LSTM) untuk mengklasifikasikan emosi pada ulasan produk berbahasa Indonesia. Kami ingin mengetahui apakah pemodelan urutan kata memberikan hasil yang lebih baik daripada representasi teks berbasis frekuensi pada dataset PRDECT-ID.

## Status proyek

Implementasi utama UTS selesai dan rangkaian notebook 01–09 telah dijalankan pada laptop kelompok menggunakan CPU, mulai dari eksplorasi data hingga evaluasi akhir, analisis kesalahan, perhitungan manual attention, dan demo inferensi lokal. Hasil eksperimen telah dibekukan; tidak ada tuning berdasarkan test set. Penyelesaian administrasi, peninjauan kontribusi anggota, dan pemeriksaan akhir pengumpulan dilakukan secara terpisah. IndoBERT hanya merupakan rencana pengembangan UAS, bukan model yang sudah dilatih dalam proyek ini.

## Dataset dan tujuan

- Dataset: Product Reviews Dataset for Emotions Classification Tasks – Indonesian (PRDECT-ID), V1.
- Sumber primer: [Mendeley Data](https://doi.org/10.17632/574v66hf2v.1).
- Sumber CSV yang dipilih: [Kaggle](https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification).
- Lisensi sumber primer: CC BY 4.0; atribusi dan keterangan perubahan tetap diperlukan.
- Input: `Customer Review`; target: `Emotion` (Anger, Fear, Happy, Love, Sadness).
- Data awal: 5.400 ulasan, 11 kolom, 29 kategori produk, 1.308 nama produk unik.

Data tidak diperoleh melalui scraping baru. Lisensi sumber primer tidak dengan sendirinya membuktikan izin pengumpulan dari platform asal; kesesuaian byte-per-byte CSV dengan arsip primer juga belum dikonfirmasi. Lihat [catatan sumber](references/DATASET.md) dan [manifest data](references/data_manifest.json). Status bukti resmi persetujuan dosen dan izin penggunaan harus dipastikan kelompok sebelum pengumpulan. Screening privasi tidak menjamin teks bebas informasi pribadi.

## Metodologi

Normalisasi ringan mencakup Unicode NFKC, casefold, perapian spasi, dan penyamaran pola URL, email, serta nomor seluler. Negasi dan urutan kata dipertahankan. Sebanyak 57 baris dari 27 kelompok konflik label dan 82 duplikat dengan label sama dikeluarkan sehingga tersisa 5.261 ulasan.

Teks yang hampir sama dikelompokkan memakai cosine similarity character trigram dengan ambang 0,90 (heuristik). Terdapat 67 kandidat pasangan pada data bersih, dengan 5.211 grup. Pembagian menggunakan StratifiedGroupKFold (20 fold, seed 42); fold 0–2 untuk test, 3–5 untuk validation, sisanya untuk train. Pemeriksaan notebook menunjukkan tidak ada irisan ID, teks ternormalisasi atau grup yang terdeteksi antar-split. Produk yang sama dapat muncul di beberapa split karena target penelitian adalah ulasan baru, bukan khusus produk baru.

| Split | Jumlah | Persentase (dibulatkan) |
|---|---:|---:|
| Train | 3.682 | 69,99% |
| Validation | 789 | 15,00% |
| Test | 790 | 15,02% |
| Total | 5.261 | 100% |

Kolom Sentiment, rating, dan metadata produk tidak digunakan sebagai input model agar perbandingan berbasis teks yang sama. Vocabulary dan IDF dipelajari dari train set saja. Validation dipakai untuk memilih konfigurasi dan checkpoint; test dipakai setelah konfigurasi dibekukan. Macro-F1 menjadi metrik utama karena distribusi lima kelas tidak seimbang.

## Konfigurasi model

| Model | Konfigurasi |
|---|---|
| Majority Dummy | Selalu memilih kelas mayoritas train |
| TF-IDF + Logistic Regression | Unigram dan unigram+bigram; C=1, min_df=1, normalisasi L2; konfigurasi terpilih: unigram |
| RNN | Unidirectional, 1 layer, 531.461 parameter |
| LSTM | Unidirectional, 1 layer, 630.533 parameter |

RNN dan LSTM memakai vocabulary train sebanyak 3.889 token termasuk PAD dan UNK, minimum frekuensi 2, panjang maksimum 64, embedding dan hidden dimension 128, batch size 32, dropout 0,3, Adam (learning rate 0,001), CrossEntropyLoss, gradient clipping, maksimal 20 epoch dan early stopping dengan patience 4. Pada reproduksi CPU, keduanya mencapai epoch terbaik pada epoch 20 dari 20 (durasi training tercatat RNN 40,60 detik dan LSTM 56,58 detik). Pada eksperimen GPU historis, keduanya berhenti pada epoch 13 dengan checkpoint terbaik epoch 9. Perbandingan ini merupakan perbandingan pipeline, bukan isolasi pengaruh arsitektur saja.

## Hasil eksperimen

### Validation set CPU aktif (789 ulasan)

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority Dummy | 33,33% | 10,00% |
| TF-IDF Unigram + LR | 59,95% | 52,46% |
| TF-IDF Unigram + Bigram + LR | 58,81% | 48,66% |
| RNN | 53,99% | 48,51% |
| LSTM | **60,84%** | **56,48%** |

### Evaluasi final test set CPU aktif (790 ulasan)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| TF-IDF Unigram + LR | **60,13%** | **54,07%** | **58,56%** |
| RNN | 49,49% | 43,90% | 49,44% |
| LSTM | 57,09% | 52,69% | 56,96% |

LSTM dipilih sebelum test karena macro-F1 validation tertinggi, 4,02 poin persentase di atas TF-IDF. Pada test set, TF-IDF memperoleh skor tertinggi di ketiga metrik. Hasil ini tidak digunakan untuk mengganti checkpoint atau melakukan tuning ulang.

| Emosi | F1 TF-IDF | F1 RNN | F1 LSTM |
|---|---:|---:|---:|
| Anger | 40,27% | 22,56% | 33,92% |
| Fear | 45,88% | 34,33% | 48,34% |
| Happy | 76,01% | 72,28% | 74,09% |
| Love | 49,20% | 45,42% | 53,97% |
| Sadness | 58,98% | 44,90% | 53,11% |

### Ketidakpastian dan eksperimen pendukung
Paired cluster bootstrap 5.000 replikasi (779 grup test, seed 42) menghasilkan selisih Macro-F1 TF-IDF–LSTM +1,38 pp (CI 95% −2,47 hingga +5,44 pp), sehingga keunggulan belum meyakinkan. TF-IDF–RNN +10,17 pp (5,69 hingga 14,61) dan LSTM–RNN +8,79 pp (4,57 hingga 12,84). Interval bersyarat pada checkpoint/split, bukan variasi training. Eksperimen validation tambahan: LR balanced 58,08% vs baseline 52,46%; LSTM pilot tanpa dropout 45,83% vs pilot referensi 43,26%. Tidak ada perubahan model utama.

### Arsip GPU historis (bukan CPU aktif)
| Model | Val. Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
|---|---:|---:|---:|---:|
| TF-IDF (CPU) | 52,46% | 60,13% | 54,07% | 58,56% |
| RNN (GPU) | 47,36% | 49,24% | 43,70% | 48,95% |
| LSTM (GPU) | 52,55% | 55,82% | 50,44% | 55,44% |

### Error analysis dan keterbatasan

Audit diagnostik mencakup 10 kesalahan LSTM (dua contoh per kelas), dengan prediksi TF-IDF dan RNN sebagai pembanding. Usulan anotasi berbantuan AI mencatat 2 emosi mirip, 2 label meragukan, 2 konteks kurang, serta masing-masing 1 negasi, slang/typo, tidak jelas dan lainnya (sarkasme). Catatan lolos validasi format 10/10; interpretasi dan privasi tetap perlu ditinjau anggota. LSTM salah pada 339 ulasan, 270 di antaranya (79,65%) dalam valensi sama; Sadness→Fear merupakan arah kesalahan menonjol (60 contoh). Sampel tersebut tidak mewakili prevalensi kesalahan seluruh test set dan tidak digunakan untuk mengubah label atau model.

Learning curve menunjukkan indikasi overfitting pada RNN dan LSTM. OOV token pada validation sebesar 17,68% (train 11,74%). Hasil berasal dari satu pembagian data dan satu seed; perbedaan CPU/GPU dan versi library dapat memengaruhi hasil. Skor probabilitas demo belum dikalibrasi. Model masih terbatas untuk ulasan ambigu dan emosi yang berdekatan.

## Menjalankan proyek (Windows CMD)

### 1. Clone dan buat virtual environment

```bat
git clone https://github.com/abdulmuinn/nlp-uts-prdect-id.git
cd nlp-uts-prdect-id
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Jika repository bersifat private, pastikan akun GitHub sudah diberi akses. Gunakan Python 3.13.9 untuk mendekati environment eksperimen. Bila sudah memiliki clone dan `.venv`, tidak perlu membuatnya ulang.

### 2. Instal PyTorch CPU-only

```bat
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -c "import sys, torch, sklearn; print(sys.executable); print(torch.__version__); print(sklearn.__version__); print('Device:', torch.rand(2,3).device); print('CUDA:', torch.cuda.is_available())"
python -m pip check
python -m ipykernel install --user --name prdect-nlp --display-name "Python (PRDECT NLP)"
```

Output yang diharapkan: PyTorch 2.11.0+cpu, Device: cpu, CUDA: False. Jika varian CUDA sudah terpasang dan kernel ditutup, uninstall torch dahulu dengan `python -m pip uninstall torch` lalu instal paket CPU di atas. Pilih kernel `.venv` atau `Python (PRDECT NLP)` pada VS Code, kemudian restart kernel. Notebook memakai CPU secara eksplisit. Tidak perlu menonaktifkan Smart App Control.

### 3. Siapkan dataset

Unduh dataset dari sumber yang dicatat pada `references/DATASET.md`, ekstrak CSV dan simpan sebagai `data/raw/PRDECT-ID Dataset.csv`. Notebook memeriksa hash terhadap `references/data_manifest.json`. Bila hash berbeda, periksa versi dan file; jangan mengganti manifest hanya agar pemeriksaan lolos.

### 4. Urutan notebook

| No. | Notebook | Fungsi |
|---|---|---|
| 01 | [Data Understanding](notebooks/01_data_understanding.ipynb) | Audit awal, EDA, duplikat, konflik label, privasi |
| 02 | [Preprocessing & Splitting](notebooks/02_preprocessing_splitting.ipynb) | Pembersihan, grouping, split dan manifest lokal |
| 03 | [NLP Representation](notebooks/03_nlp_representation.ipynb) | BoW, TF-IDF manual, n-gram, embedding, panjang token |
| 04 | [TF-IDF Baseline](notebooks/04_tfidf_baseline.ipynb) | Training baseline dan pemilihan dengan validation |
| 05 | [RNN & LSTM](notebooks/05_rnn_lstm.ipynb) | Training sequence, learning curve, checkpoint |
| 06 | [Model Evaluation](notebooks/06_model_evaluation.ipynb) | Evaluasi test dengan model yang sudah dibekukan |
| 07 | [Error Analysis](notebooks/07_error_analysis.ipynb) | Analisis pasangan kelas dan audit 10 ulasan |
| 08 | [Attention & Transformer](notebooks/08_attention_transformer.ipynb) | Perhitungan manual dan verifikasi NumPy |
| 09 | [Live Model Demo](notebooks/09_live_model_demo.ipynb) | Inferensi tiga model dan contoh diagnostik |

Untuk reproduksi dari clone baru, jalankan notebook secara berurutan. Notebook 08 merupakan latihan mandiri tanpa checkpoint. Model 04 memiliki flag `DOSEN_MENYETUJUI`, `LEGALITAS_DAN_PRIVASI_DITINJAU`, dan `CLEANING_DAN_SPLIT_DISEPAKATI`; pastikan kondisi tersebut benar-benar terpenuhi sebelum mengaktifkannya. Untuk notebook 06, `EVALUASI_FINAL = True` hanya setelah konfigurasi final disepakati. Notebook 07 memerlukan pengisian manual empat kolom audit pada folder run `models/academic_upgrade/phase07/<evaluation_id>/error_review_lstm.csv`; catatan asli perlu ditransfer secara privat atau ditinjau ulang, bukan dibuat otomatis oleh notebook.

Jika artefak hasil eksperimen asli sudah tersedia, tidak perlu menjalankan ulang training. Pertahankan salinan artefak dan metadata asli. Jika mereproduksi dari awal, gunakan clone atau folder kerja terpisah agar hasil baru tidak menimpa hasil UTS yang telah dibekukan. Notebook evaluasi/demo memeriksa hash dan konsistensi prediksi; bila pemeriksaan gagal, telusuri perbedaan lingkungan atau artefak, jangan menonaktifkan pemeriksaan.

### 5. Live demo

Jalankan notebook 09 setelah artefak dari notebook 04–06 tersedia. Ubah `ULASAN` pada bagian input teks baru, kemudian jalankan cell tersebut. Untuk contoh test yang sudah dipilih, gunakan `PILIHAN = 'Mudah'`, `'Sulit'`, atau `'Kesalahan'`. Default `TAMPILKAN_TEKS_TEST = False` menjaga teks ulasan tidak tampil dalam output yang dibagikan. Jika ditampilkan secara lokal, tinjau privasi terlebih dahulu.

Contoh input ilustratif: "Barangnya bagus, tetapi saya takut cepat rusak." Pada demo yang telah dijalankan, ketiga model memilih Happy (TF-IDF 69,51%, RNN 96,11%, LSTM 99,71%). Input tersebut tidak memiliki label acuan; skor tinggi tidak menjamin prediksi benar.

## Environment reproduksi CPU aktif
| Komponen | Versi/perangkat |
|---|---|
| Python | 3.13.9 |
| scikit-learn | 1.8.0 |
| PyTorch | 2.11.0+cpu |
| Perangkat | CPU |
| Seed | 42 |

Arsip eksperimen GPU menggunakan PyTorch 2.11.0+cu126 dan NVIDIA RTX 3060 Laptop GPU. Audit 9 Desember 2026 mencocokkan hash artefak, manifest, split dan metrik dari hasil laptop; pemeriksaan tidak melatih ulang checkpoint. Versi utama tercatat di `requirements.txt` dan snapshot CPU yang benar di `models/environment_snapshot.txt`. Setelah verifikasi kernel, perbarui snapshot dengan `python -m pip freeze > models\environment_snapshot.txt` jika environment berubah; jangan memakai snapshot CUDA lama. Dependency transitif belum terkunci sepenuhnya. Hasil lintas perangkat tidak dijamin bit-identik.

### Troubleshooting

- `ModuleNotFoundError: torch`: pastikan kernel dan terminal menunjuk ke `.venv`, lalu instal PyTorch yang sesuai.
- `CUDA: False`: ini normal dan diharapkan pada proyek CPU-only.
- `WinError 4551`: Windows Code Integrity dapat memblokir DLL PyTorch, seperti `c10.dll`. Gunakan paket resmi, periksa log Code Integrity dan kebijakan Windows Security. WSL2 dapat dipertimbangkan sebagai alternatif. Jangan menonaktifkan proteksi Windows sebagai syarat umum proyek; pada perangkat terkelola, hubungi administrator.
- Ketidaksesuaian hash atau prediksi: periksa dataset, checkpoint, vocabulary, manifest, versi library dan perangkat. Jangan memaksa evaluasi dengan file yang berbeda.

## Struktur repository

```text
nlp-uts-prdect-id/
├── contribution/           # LOG.md, tanggung jawab dan catatan kontribusi
├── data/
│   ├── raw/                # CSV asli (lokal)
│   └── processed/          # train, validation, test dan manifest (lokal)
├── models/
│   ├── baseline/           # TF-IDF dan metadata (lokal)
│   ├── sequence/           # RNN/LSTM, vocabulary dan metadata (lokal)
│   └── evaluation/         # metrik, prediksi dan audit (lokal)
├── notebooks/              # 01–09
├── presentation/           # PPT UTS
├── references/             # sumber dan manifest dataset
├── reports/                # laporan UTS (dapat disimpan lokal)
├── src/                    # ruang untuk kode pendukung
├── .gitignore
├── README.md
└── requirements.txt
```

Data mentah, data olahan, checkpoint dan CSV audit tidak diunggah ke GitHub. Jangan menggunakan `git add -f` untuk melewati `.gitignore`. Model Joblib hanya boleh dimuat dari hasil training lokal atau sumber yang dipercaya karena pemuatan dapat menjalankan kode. Sebelum commit notebook, tinjau output dan hapus yang memuat teks ulasan atau informasi pribadi. Jangan unggah laporan lokal atau file temporer Office. File yang sudah tracked tidak menjadi untracked hanya karena pengaturan .gitignore.

## Kolaborasi kelompok

| Anggota | Tanggung jawab yang dialokasikan |
|---|---|
| 1 | Dataset, EDA, preprocessing dan splitting (01–02) |
| 2 | Representasi teks dan baseline (03–04) |
| 3 | RNN/LSTM, attention dan Transformer (05, 08) |
| 4 | Evaluasi, error analysis dan live demo (06, 07, 09) |

Lihat [LOG.md](contribution/LOG.md) untuk pembagian pekerjaan. Alokasi tersebut bukan bukti kepengarangan commit; kontribusi nyata dicatat dan diverifikasi masing-masing anggota. Form resmi kontribusi bertanda tangan disiapkan terpisah untuk pengumpulan.

## Referensi

1. PRDECT-ID Dataset (2022), Mendeley Data V1. https://doi.org/10.17632/574v66hf2v.1
2. PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks, Data in Brief 44 (2022), 108554. https://doi.org/10.1016/j.dib.2022.108554
3. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. https://doi.org/10.1162/neco.1997.9.8.1735
4. Vaswani, A., dkk. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762

## Rencana singkat pengembangan

Untuk UAS, model kontekstual seperti IndoBERT dan subword tokenization dapat diuji untuk mengatasi keterbatasan vocabulary dan konteks. Pengembangan tersebut belum dilaksanakan. Data test UTS yang telah dilihat tidak akan dianggap sebagai evaluasi independen baru untuk eksperimen lanjutan.
