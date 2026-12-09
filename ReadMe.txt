================================================================================
TUGAS PEMROGRAMAN AKHIR FORENSIC TEXT (IT9443)
TUGAS A: DETEKSI DOKUMEN DUPLIKAT ATAU HAMPIR DUPLIKAT MENGGUNAKAN SIMHASH
================================================================================

1. IDENTITAS KELOMPOK (WAJIB DIISI SEBELUM DIKUMPULKAN KE ECLASS)
--------------------------------------------------------------------------------
Silakan lengkapi nama dan NIM seluruh anggota kelompok di bawah ini sesuai
Subbab 1.1 poin 8 Panduan Tugas Pemrograman Akhir:

- Anggota 1 : [Isi Nama Lengkap] - [Isi NIM]
- Anggota 2 : [Isi Nama Lengkap] - [Isi NIM]
- Anggota 3 : [Isi Nama Lengkap] - [Isi NIM]
- Anggota 4 : [Isi Nama Lengkap] - [Isi NIM]
- Mata Kuliah: Forensic Text (IT9443) — Prodi Informatika, FTI UKDW


2. DESKRIPSI SINGKAT & KORPUS MINI
--------------------------------------------------------------------------------
Program ini mengimplementasikan algoritma Simhash dari nol (tanpa library Simhash
eksternal, tanpa machine learning, tanpa embedding, dan tanpa API berbayar) sesuai
seluruh 17 ketentuan teknis Tugas A pada Panduan Tugas Pemrograman Akhir IT9443,
termasuk Bonus 5% perhitungan persentase kemiripan berbasis pasangan kalimat.

Korpus mini terdiri dari 5 dokumen berita/klarifikasi hoaks (.txt) mengenai klaim
Sri Sultan Hamengkubuwono X menghentikan program MBG di DIY:

- D1 : dokumen1.txt — Pemprov Jateng (Tim.Padhang, 23 November 2026)
- D2 : dokumen2.txt — Tirto (Tim Riset Tirto, 20 Nov 2026 14:00 WIB)
- D3 : dokumen3.txt — InfoPublik (Putri / Redaksi, 23 November 2026)
- D4 : dokumen4.txt — Detik / detikJogja (Aditya Mardiastuti, 20 Nov 2026)
- D5 : dokumen5.txt — Komdigi (20 November 2026)

Catatan Korpus:
- Lima dokumen asli (`dokumen1.txt` s.d. `dokumen5.txt`) tetap dipertahankan utuh
  dan TIDAK diubah.
- Hasil pemisahan metadata header (judul, subjudul, penulis, redaktur, tanggal,
  kategori) dan elemen non-isi situs (`Penjelasan:`, `Penelusuran Fakta`,
  `Kesimpulan`, `Klarifikasi Hoaks • Hoaks•`) disimpan terpisah pada folder
  `korpus_bersih/` beserta `korpus_bersih/metadata_korpus.json`.
- Hasil program menunjukkan tingkat kemiripan teks berdasarkan Simhash, BUKAN
  vonis plagiarisme terhadap penerbit.


3. STRUKTUR PROYEK
--------------------------------------------------------------------------------
Fortext_uas/
├── .streamlit/config.toml          # Konfigurasi tema dasar Streamlit (Navy Editorial)
├── dokumen1.txt ... dokumen5.txt   # 5 dokumen korpus asli (tidak diubah)
├── korpus_bersih/                  # Teks isi bersih dan metadata terpisah
│   ├── dokumen1.txt ... dokumen5.txt
│   └── metadata_korpus.json
├── text_processing.py              # Pembersihan metadata, normalisasi, segmentasi, shingling
├── simhash_core.py                 # Simhash b-bit (SHA-256), XOR, 2>>B shift, sortir & re-indeks
├── comparison.py                   # Perbandingan 2 dokumen, Langkah 12–17, & 10 pasangan unik
├── prepare_corpus.py               # Skrip pembuat folder korpus_bersih/ dari dokumen asli
├── ui_theme.py                     # Token desain, palet tema warna, ikon SVG & preset UI
├── app.py                          # Antarmuka web interaktif Streamlit
├── test_simhash.py                 # 11 pengujian otomatis (unittest)
├── requirements.txt                # Daftar pustaka Python yang diperlukan
└── ReadMe.txt                      # Dokumen panduan ini

Catatan Pengarsipan (.zip / .rar untuk eClass):
Saat mengarsipkan proyek untuk diunggah ke eClass, cukup sertakan seluruh berkas
di atas dan JANGAN mengikutsertakan folder lingkungan/cache lokal seperti `.venv/`,
`.git/`, `__pycache__/`, atau `.gemini/`.


4. CARA INSTALASI
--------------------------------------------------------------------------------
Prasyarat: Python 3.9 atau lebih baru (direkomendasikan Python 3.10–3.12).

1) Buka terminal / PowerShell di folder proyek.
2) (Opsional) Buat dan aktifkan virtual environment:
   - macOS / Linux : `python3 -m venv .venv && source .venv/bin/activate`
   - Windows       : `python -m venv .venv && .venv\Scripts\activate`
3) Pasang dependensi dengan perintah:

       python -m pip install -r requirements.txt


5. CARA MENJALANKAN PROGRAM & PENGUJIAN
--------------------------------------------------------------------------------
a) (Opsional) Menjalankan ulang pembersihan korpus dari file asli ke `korpus_bersih/`:

       python prepare_corpus.py

b) Menjalankan aplikasi antarmuka Streamlit:

       python -m streamlit run app.py

   (Jika memakai virtual environment `.venv` tanpa mengaktifkannya terlebih dahulu
   di macOS/Linux: `.venv/bin/python -m streamlit run app.py`.)

   Catatan: Jangan menjalankan dengan `python app.py` saja karena Streamlit
   membutuhkan runner server web. Setelah berjalan, buka tautan lokal yang tampil
   di terminal (umumnya http://localhost:8501) pada browser.

   Ringkasan fitur pada antarmuka (3 tab):
   - Tab 1 (Bandingkan 2 Dokumen):
     * Pilih 2 dokumen korpus (termasuk opsi Dokumen Uji Kosong D0).
     * Kartu kesimpulan visual, bar progres, dan 4 metrik KPI ringkas.
     * 4 mode tampilan detail:
       1) Pasangan Kalimat Mirip (jarak Hamming, kemiripan bit %, status 1-ke-1,
          dan hasil XOR biner).
       2) Baca Artikel Berdampingan dengan penanda warna lembut.
       3) Tabel Fingerprint b-bit (biner & desimal presisi penuh).
       4) Langkah 14 & 15: Operasi 2 Shift Kanan (`2 >> B`), Update Desimal,
          Sortir Kecil->Tinggi, Update Indeks, & Hitung Ulang Jarak Hamming
          (tetangga berdekatan tabel terurut maupun penuh Dok A x Dok B).
   - Tab 2 (Semua 10 Pasangan):
     * Ringkasan 10 pasangan unik C(5, 2) lengkap dengan jumlah tetangga Langkah 15
       dan matriks kemiripan 5x5 berwarna.
   - Tab 3 (Korpus & Inspeksi Simhash):
     * Daftar 5 dokumen korpus, pembanding teks asli vs bersih, serta inspeksi
       penuh 1 kalimat (Langkah 4–14: normalisasi, shingle, TF, hash desimal &
       biner, vektor akumulasi v, fingerprint asli, dan hasil `2 >> B`).
   - Pengaturan Sidebar:
     * Aturan ambang Langkah 16 (`< K` baku sesuai PDF, atau `<= K`) + preset cepat.
     * Mode shingle (`Unigram` sesuai Langkah 6 / `Unigram + Bigram` sesuai Langkah 9).
     * Mode shift `2 >> B` (`Rotasi Kanan 2-bit / Circular` baku atau `Shift Logis`).
     * Kustomisasi dimensi vektor `b` (32 / 64 / 128 bit), tema warna, dan batas kategori.

c) Menjalankan pengujian otomatis (11 unit test, kompatibel Python 3.9+):

       python -m unittest test_simhash.py -v


6. PEMETAAN PEMENUHAN 17 LANGKAH PANDUAN TUGAS A (SUBBAB 1.3)
--------------------------------------------------------------------------------
1–2. Korpus mini 5 dokumen `.txt` dari situs web (`dokumen1.txt`–`dokumen5.txt`).
3.   Program membandingkan 2 dokumen (serta seluruh 10 pasangan) dengan Simhash.
4.   Normalisasi teks: seluruh huruf diubah menjadi huruf kecil (`normalize_text`),
     tanpa stemming dan tanpa penghapusan stopword.
5.   Segmentasi kalimat (`segment_sentences`) menjaga keutuhan tanda kutip serta
     domain situs (`harianjogja.com`), dan memberi ID unik (`D1-K1`, `D1-K2`, ...).
6.   Pembentukan shingle per kalimat ukuran unigram/token `[a-z0-9]+` (baku),
     disertai opsi `Unigram + Bigram` (merujuk penyebutan pada Langkah 9 PDF).
7.   Hash unik deterministik dalam desimal memakai SHA-256 yang dipotong `b` bit
     (`deterministic_hash_64bit`), konsisten antar proses meskipun `PYTHONHASHSEED`
     berubah.
8.   Perhitungan frekuensi term (`TF`) per kalimat (`compute_tf`) sebagai bobot.
9.   Penentuan dimensi vektor `b` (baku 64 bit, dapat diubah ke 32/128 bit) dan
     konversi hash tiap shingle ke bilangan biner tepat `b` bit (`int_to_binary`).
10.  Akumulasi vektor `v` berdimensi `b`: `+TF` jika bit hash adalah `1`, dan
     `-TF` jika bit hash adalah `0` (`compute_accumulation_vector`).
11.  Pembentukan fingerprint kalimat: komponen vektor `<= 0` menjadi `0`, dan
     komponen `> 0` menjadi `1` (`vector_to_fingerprint`).
12.  Penyimpanan fingerprint tiap kalimat (`SentenceFingerprint`) dan perhitungan
     jarak Hamming antarkalimat Dok A vs Dok B via operasi XOR (`fp_a ^ fp_b`).
13.  Perhitungan jumlah bit `1` pada hasil XOR menggunakan fungsi bawaan Python
     (`bin(xor_val).count("1")` agar kompatibel di Python 3.8, 3.9, dan 3.10+).
14.  Operasi 2 shift ke kanan (`2 >> B`), pembaruan nilai desimal, dan perhitungan
     ulang jarak Hamming (`shift_right_bits`, `apply_right_shift`, dan
     `compute_shift_and_sort_stage`). Mendukung mode baku **Rotasi Kanan 2-Bit
     (Circular Right Shift — standar tabel terurut Simhash)** agar seluruh `b` bit
     tetap utuh, serta opsi **Shift Logis Kanan (`B >> 2`)** di antarmuka.
15.  Pengurutan nilai desimal dari kecil ke tinggi, pembaruan indeks (`1..N` per
     dokumen dan `1..(N_A+N_B)` pada tabel gabungan), lalu perhitungan ulang jarak
     Hamming baik antar tetangga berdekatan pada tabel terurut maupun seluruh
     pasangan Dok A x Dok B (`sort_and_reindex_fingerprints`).
16.  Klasifikasi pasangan kalimat mirip berdasarkan aturan ambang baku
     `Jarak Hamming < K` (sesuai redaksi PDF "kurang dari nilai ambang", baku
     `K = 4` untuk jarak 0–3 bit), disertai opsi inklusif `<= K`.
17.  Bonus 5%: perhitungan persentase kemiripan dokumen berbasis jumlah pasangan
     kalimat berjarak Hamming minimal dengan pencocokan satu-ke-satu.


7. RUMUS PERSENTASE KEMIRIPAN (BONUS LANGKAH 17) & KATEGORI
--------------------------------------------------------------------------------
Untuk menghindari penghitungan ulang satu kalimat terhadap banyak kalimat sekaligus,
program membedakan:
- Pasangan Kandidat : semua pasangan (A_i, B_j) yang memenuhi aturan ambang aktif.
- Pasangan Cocok Satu-ke-Satu (M): himpunan bagian dari pasangan kandidat yang
  dipilih secara greedy mulai dari jarak Hamming terkecil, dengan syarat setiap
  ID kalimat Dokumen A dan Dokumen B dipakai maksimal satu kali (M <= min(N_A, N_B)).

Rumus Persentase Kemiripan Utama (Sørensen-Dice berbasis kalimat 1-ke-1):

    Persentase Kemiripan (%) = (2 * M) / (N_A + N_B) * 100%

Keterangan:
- M   = jumlah pasangan kalimat yang cocok satu-ke-satu
- N_A = jumlah kalimat Dokumen A
- N_B = jumlah kalimat Dokumen B
- Nilai selalu berada pada rentang 0% sampai 100% dan bersifat simetris.
- Jika N_A = 0 atau N_B = 0 (dokumen kosong), persentase ditetapkan 0.00%.

Metrik pendukung:
- Cakupan Dokumen A (%) = (M / N_A) * 100%
- Cakupan Dokumen B (%) = (M / N_B) * 100%

Batas Kategori Kemiripan Baku (dapat disesuaikan di sidebar):
- Duplikat         : >= 80%
- Hampir Duplikat  : 30% s.d. < 80%
- Kemiripan Rendah : < 30%
