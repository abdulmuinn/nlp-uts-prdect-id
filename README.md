# Customer Emotion Classification — UTS NLP

Proyek kelompok (4 anggota), Universitas Cakrawala. Kami ingin membandingkan TF-IDF + Logistic Regression dengan LSTM untuk mengklasifikasikan emosi pada ulasan produk berbahasa Indonesia. RNN tambahan dan IndoBERT untuk UAS masih berupa usulan.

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

## Temuan awal
CSV memiliki 5.400 baris dan 11 kolom. Ada 27 kelompok teks dengan label emosi berbeda setelah normalisasi ringan. Kolom Sentiment berkaitan langsung dengan kelompok emosi, sehingga tidak digunakan sebagai fitur. Near-duplicate diperiksa secara heuristik, bukan keputusan otomatis. Lihat notebook untuk bukti dan rencana tindak lanjut.

## Git dan kolaborasi
Repository lokal sudah diinisialisasi pada branch main dengan commit awal yang dibuat oleh asisten sebagai scaffold, bukan kontribusi mahasiswa. Atur identitas Git masing-masing sebelum commit pekerjaan. Buat repository private kosong di GitHub, tambahkan remote origin, lalu push main. Undang anggota sebagai kolaborator. Jangan unggah dataset mentah, data pribadi, atau token. Nama akhir mengikuti format dosen: NLP_UTS_KELOMPOK-XX_PRDECT-ID (nomor belum diberikan).

## Pembagian tugas sementara
Anggota 1: data dan EDA; Anggota 2: baseline; Anggota 3: LSTM; Anggota 4: evaluasi, attention dan demo. Semua anggota ikut dokumentasi dan presentasi. Catat kontribusi aktual di `contribution/LOG.md`.
