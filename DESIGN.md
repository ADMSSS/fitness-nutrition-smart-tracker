# Design Direction: Fitness & Nutrition Smart Tracker

## Design Read

Membaca produk ini sebagai: **meja kerja analitik kebugaran dan nutrisi akademik** untuk mahasiswa dan dosen penguji, bergaya **catatan laboratorium editorial yang tenang dan terukur**, dengan dial **ENERGY 2 / RHYTHM 2 / MOTION 1**.

`Dial: ENERGY 2 / RHYTHM 2 / MOTION 1`

---

## Tiga Dial Liveliness

- **ENERGY 2 (Balanced):** Kontras tipografi dan angka hasil prediksi dibuat tegas tanpa efek glow, gradien neon, atau tekstur noise. Setiap layar memiliki satu titik fokus data yang jelas.
- **RHYTHM 2 (Consistent with deliberate breaks):** Komposisi tiap menu mengikuti pekerjaan utamanya, bukan satu template seragam:
  - Menu 1 (Prediksi Kalori): 2 kolom asimetris (7:5) antara formulir parameter fisik dan lembar hasil pembakaran kalori.
  - Menu 2 (Pencari Menu & Nutrisi KNN): bilah input 7 makronutrisi lebar penuh di atas, diikuti ringkasan voting dan tabel 8 kolom rekomendasi menu terdekat di bawah.
  - Menu 3 (Klasifikasi Resep Naive Bayes): 2 kolom seimbang (6:6) antara teks bahan dan batang probabilitas 4 kelas plus token TF-IDF.
  - Menu 4 (Riwayat Aktivitas): bilah filter berindikator aktif di atas tabel catatan penuh dengan empty state beraksi langsung.
  - Menu 5 (Evaluasi Model): tab algoritma, strip metrik inti, grafik Matplotlib, dan tabel eksperimen langsung berada di atas lipatan layar (above the fold), ditutup oleh peta alur 3 pipeline yang ringkas dan interaktif dengan keyboard di bawahnya.
- **MOTION 1 (Calm):** Transisi hanya hadir saat ada interaksi pengguna (hover/press tombol, perpindahan indikator tab aktif, buka/tutup drawer mobile). Tidak ada animasi loop tanpa henti, tidak ada animasi hitung naik angka dari nol, dan tidak ada efek kartu melayang pada elemen yang tidak bisa diklik. Seluruh transisi berhenti pada `prefers-reduced-motion: reduce`.

---

## Identitas & Motif Khas (Identity Motif)

1. **Penomoran indeks editorial (`01` sampai `05`) pada rel navigasi:** Menggantikan paket ikon garis tipis seragam dengan nomor indeks tabular yang merujuk urutan modul presentasi akademik.
2. **Garis aksen puncak 3px (`border-top: 3px solid var(--accent)`):** Dipasang secara selektif hanya pada satu elemen fokus utama di layar hasil (kartu total kalori Menu 1 dan sel metrik utama Menu 5) agar hierarki visual langsung terbaca tanpa kartu hitam berglow.
3. **Harmoni langsung dengan grafik Matplotlib (`ml/plotting.py`):** Seluruh 5 grafik evaluasi memakai palet `#14342B` / `#1F6E5C` (Botanical Pine) dan `#C2572A` (Terracotta) di atas putih `#FFFFFF`. Antarmuka web diturunkan langsung dari warna data tersebut.

---

## Sistem Warna (R-29 & R-25)

Palet dibatasi pada **netral kertas arsip** ditambah **1 warna aksen utama** (`Botanical Pine`), serta warna semantik terbatas hanya untuk kategori/status bermakna.

| Token | Nilai | Fungsi | Rasio Kontras Terukur |
|---|---|---|---|
| `--bg` | `#F5F3EE` | Kanvas kertas hangat (mengurangi silau layar saat membaca tabel & plot putih) | Ink `#1A2320` = 14,51:1 |
| `--rail` | `#EBE7DF` | Rel navigasi samping kiri | Ink `#1A2320` = 13,05:1 |
| `--surface` | `#E4DFD5` | Permukaan inset / hover kontrol | Muted rail `#4A5350` = 5,98:1 |
| `--card` | `#FFFFFF` | Lembar konten, formulir, tabel, bingkai grafik Matplotlib | Ink `#1A2320` = 16,09:1 |
| `--ink` | `#1A2320` | Teks utama dan angka inti | 14,51:1 hingga 16,09:1 |
| `--muted` | `#525B58` | Subjudul, label formulir, header tabel | 6,32:1 (bg), 7,01:1 (card) |
| `--muted-rail` | `#4A5350` | Label sekunder di atas rel navigasi | 6,44:1 (rail), 5,98:1 (surface) |
| `--accent` | `#19594B` | **Aksen tunggal**: CTA utama, penanda menu aktif, garis fokus metrik utama, baris skenario ekspor | Putih di atas accent = 8,17:1; accent di atas putih = 8,17:1 |
| `--accent-hover` | `#124439` | State hover tombol utama | Putih = 10,99:1 |
| `--accent-tint` | `#EAF3F0` | Latar sorotan halus (baris skenario 80:20, badge High-Protein, lembar hasil fokus) | Accent = 7,22:1 |
| `--warm` | `#9D3F1A` | Semantik terbatas: Intensitas Tinggi, kategori High-Calorie, koefisien negatif | Di atas `#FCF2ED` = 6,03:1 |
| `--danger` | `#991B1B` / `#B91C1C` | Semantik terbatas: aksi hapus dan pesan validasi gagal | 7,60:1 (tint), 6,47:1 (btn) |

---

## Tipografi (R-06)

- **Instrument Sans (`--font-sans`):** Dipilih untuk seluruh judul, navigasi, label status (`Siap`, `Belum dilatih`), nama fitur, dan teks penjelasan karena karakter humanisnya tetap bersih dan mudah dipindai pada tabel data padat.
- **DM Mono (`--font-mono`):** Dibatasi ketat **hanya untuk angka tabular** (`font-variant-numeric: tabular-nums`: kalori, persen, R², MAE, RMSE, jarak Euclidean, input angka, stempel waktu, nomor indeks) serta potongan perintah terminal nyata (`python ml/train_all_models.py`). Tidak dipakai untuk badge status atau dekorasi.

---

## Keputusan Visual Satu Baris (R-31)

- **Warna:** Netral kertas hangat dengan satu aksen Botanical Pine `#19594B` agar selaras langsung dengan grafik evaluasi Matplotlib dan mempertahankan kontras tinggi di atas 5,9:1.
- **Tata letak:** Rel navigasi kiri tetap di desktop dan drawer geser di mobile agar perpindahan antar 5 modul cepat selama sesi demo dosen, dengan evaluasi metrik diletakkan langsung di atas lipatan layar.
- **Tipografi:** Instrument Sans untuk keterbacaan teks akademik dan DM Mono eksklusif untuk angka tabular supaya kolom desimal sejajar vertikal.
- **Spasi:** Skala spasi terstruktur (16px di dalam fieldset, 24px antar panel utama, 32px ruang kerja desktop) sehingga grup input dan tabel hasil terpisah tegas.
- **Kartu & elevasi (R-12):** Semua kartu duduk datar dengan garis batas `1px solid var(--line)`; bayangan (`box-shadow`) hanya digunakan pada modal lightbox, dialog konfirmasi, dan drawer mobile yang benar-benar mengambang di atas konten.
- **Ikon & aset (R-04, R-23):** Tidak memakai paket ikon garis tipis seragam atau logo merek pihak ketiga; identitas header murni tipografi, navigasi memakai indeks `01` sampai `05`, dan ikon SVG hanya dipakai untuk kontrol standar hamburger/tutup pada drawer dan modal.
- **Performa (R-40):** Seluruh CSS dikemas sebagai berkas lokal `static/css/app.css` tanpa skrip CDN runtime yang memblokir render di `<head>`, dan seluruh `<img>` membawa dimensi intrinsik eksplisit.
