# Log kontribusi individu

**Proyek:** Klasifikasi Emosi Ulasan Produk Berbahasa Indonesia pada Dataset PRDECT-ID  
**Mata kuliah:** Natural Language Processing — UTS  
**Jumlah anggota:** 4 orang  
**Repository:** https://github.com/abdulmuinn/nlp-uts-prdect-id  
**Referensi versi teknis UTS:** `e55f8ed` (reproduksi CPU, 9 Desember 2026).

## 1. Pembagian tanggung jawab

Pembagian berikut merupakan penugasan untuk meninjau, menguji, mendokumentasikan, dan mempresentasikan artefak proyek yang sudah tersedia. Commit dan hasil pengujian pada tabel adalah referensi hasil proyek, bukan bukti kepengarangan individu. Nama, tanggal pelaksanaan, kontribusi aktual, dan penggunaan alat bantu perlu dikonfirmasi oleh masing-masing anggota.

| Nama | Tugas | File/cell | Commit | Hasil pengujian | Kendala/keputusan | Peran presentasi |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Anggota 1**<br>LAILY SULUSIYAH<br>24110500020 | Review dataset, legalitas, EDA, cleaning, duplikat, konflik label, dan pembagian data | `01_data_understanding.ipynb`<br>`02_preprocessing_splitting.ipynb`<br>`references/DATASET.md` | Referensi:<br>`8c88326`<br>`e588ea7` | Hasil proyek:<br>• 5.400 data awal<br>• 5.261 data setelah cleaning<br>• Train: 3.682<br>• Validation: 789<br>• Test: 790<br>• Tidak ada irisan ID, teks normalisasi, atau grup terdeteksi | • 57 baris konflik label dikeluarkan<br>• 82 duplikat berlabel sama dikeluarkan<br>• Near-duplicate dikelompokkan dalam split yang sama | Latar belakang, dataset, EDA, preprocessing, dan split |
| **Anggota 2**<br>ANNUR SYAHRIN AISYAH<br>24110500014 | Review tokenization, BoW, TF-IDF, unigram/bigram, token ID, padding, embedding, dan baseline Logistic Regression | `03_nlp_representation.ipynb`<br>`04_tfidf_baseline.ipynb` | Referensi:<br>`3fbe79c`<br>`27b49ff` | Hasil proyek:<br>• Perhitungan manual TF-IDF sesuai scikit-learn<br>• Validation accuracy unigram: 59,95%<br>• Validation macro-F1 unigram: 52,46% | • Unigram lebih baik daripada unigram + bigram pada validation<br>• Vocabulary dan IDF dipelajari hanya dari train | Representasi teks dan baseline machine learning |
| **Anggota 3**<br>ALLAN ARDI WINATA<br>24110500025 | Review vocabulary, DataLoader, RNN, LSTM, early stopping, learning curve, perhitungan manual Attention, serta dasar Transformer | `05_rnn_lstm.ipynb`<br>`08_attention_transformer.ipynb` | Referensi:<br>`11cb84f`<br>`8a70f89` | Hasil proyek:<br>• Validation macro-F1 RNN: 48,51%<br>• Validation macro-F1 LSTM: 56,48%<br>• Checkpoint terbaik: epoch 20 (RNN dan LSTM, 20/20 epoch)<br>• Perhitungan Attention sesuai NumPy | • Terdapat indikasi overfitting<br>• OOV validation: 17,68%<br>• Kendala WinError 4551 pada perangkat training telah ditangani<br>• Reproduksi aktif CPU-only; GPU merupakan arsip historis | Arsitektur RNN/LSTM, training, Attention, dan Transformer |
| **Anggota 4**<br>ABDUL MUIN<br>24110500024 | Review evaluasi final, classification report, confusion matrix, audit 10 contoh kesalahan, dan live demo | `06_model_evaluation.ipynb`<br>`07_error_analysis.ipynb`<br>`09_live_model_demo.ipynb` | Referensi:<br>`433471e`<br>`a34fab8`<br>`7c536a4` | Hasil proyek:<br>• Test macro-F1 TF-IDF: 54,07%<br>• Test macro-F1 RNN: 43,90%<br>• Test macro-F1 LSTM: 52,69%<br>• Audit berbantuan AI: 10/10 lengkap secara format, belum diverifikasi independen<br>• Inferensi demo berjalan | • LSTM dipilih sebelum test berdasarkan validation<br>• TF-IDF memiliki Macro-F1 test tertinggi; CI 95% selisih TF-IDF–LSTM mencakup nol<br>• Tidak ada tuning ulang<br>• Isi dan privasi audit perlu ditinjau | Hasil evaluasi, error analysis, live demo, dan kesimpulan |

## 2. Tanggung jawab bersama

- Menyusun dan memeriksa laporan UTS serta slide presentasi sesuai bagian masing-masing.
- Meninjau kebenaran interpretasi hasil, privasi data, dan bukti legalitas serta persetujuan dosen.
- Memeriksa dokumentasi README, termasuk instalasi PyTorch CPU-only.
- Memahami alur proyek secara keseluruhan dan mempersiapkan sesi tanya jawab.
- Menyepakati hasil akhir dan tidak melakukan tuning berdasarkan test set yang sudah dibuka.

## 3. Dasar hasil eksperimen dan verifikasi

Hasil pada tabel merupakan reproduksi CPU aktif, menggunakan Python 3.13.9, PyTorch 2.11.0+cpu, scikit-learn 1.8.0 dan seed 42. Sumber hasil: notebook 04–07 dan artefak lokal `models/baseline/validation_metrics.csv`, `models/sequence/validation_metrics.csv`, `models/evaluation/comparison.csv` serta metadata terkait. GPU historis dilaporkan terpisah: validation Macro-F1 RNN 47,36% dan LSTM 52,55%; test Macro-F1 RNN 43,70% dan LSTM 50,44%; epoch terbaik 9 untuk keduanya. Angka GPU bukan hasil CPU aktif.