# Paket Awal Submission Fastsend

Paket ini berisi tujuh CSV mentah, data dictionary, dan panduan impor melalui DBeaver. Baca Instruksi Submission Akhir untuk aturan bisnis, spesifikasi query, angka kontrol, dan ketentuan penilaian.

**Seluruh script SQL dibuat sendiri oleh peserta**.

## Isi paket

- `data/` berisi tujuh CSV mentah. Pertahankan isi dan urutan baris setiap file.
- `DATA_DICTIONARY.md` menjelaskan kolom, tipe data `core`, nilai yang diperbolehkan, dan hubungan antartabel.
- `PANDUAN_IMPORT_DBEAVER.md` menjelaskan cara mengimpor CSV ke tabel staging dan memeriksa hasil impor.

## Urutan pengerjaan

1. **Siapkan database kosong.** Buat database PostgreSQL khusus Fastsend dan hubungkan DBeaver ke database tersebut.
2. **Buat ERD dan skema `core`.** Gunakan data dictionary dan aturan bisnis sebagai acuan. Tulis dan jalankan `sql/01_schema.sql` untuk membuat tabel `core`, relasi, dan constraint.
3. **Buat `sql/02_load.sql`.** Tulis **Bagian A** untuk membuat schema `staging` dan tujuh tabel yang sesuai dengan CSV. Gunakan nama kolom sesuai header, tipe `TEXT` untuk semua kolom sumber, dan `raw_row_no` yang dibuat otomatis. Tulis **Bagian B** untuk menampilkan nama sumber dan jumlah baris aktual setiap tabel staging. Kedua bagian harus dapat dijalankan secara terpisah.
4. **Jalankan Bagian A, lalu impor CSV.** Impor setiap file melalui **Import Data** di DBeaver ke tabel staging yang kosong. Ikuti pengaturan dan pemetaan kolom dalam `PANDUAN_IMPORT_DBEAVER.md`. Biarkan `raw_row_no` diisi otomatis dan pertahankan urutan baris CSV.
5. **Jalankan Bagian B.** Setelah ketujuh CSV selesai diimpor, lakukan commit jika koneksi menggunakan manual commit. Jalankan Bagian B dan cocokkan hasil setiap tabel dengan angka kontrol. Total staging adalah **14.494 baris**.
6. **Bersihkan data dan periksa integritas.** Buat dan jalankan `sql/03_cleaning.sql` mengikuti urutan cleaning. Setelah `core` terisi, buat dan jalankan `sql/04_integrity_checks.sql` sesuai target Kriteria 4.
7. **Buat query analitik.** Jalankan Q01 dan Q02 untuk Basic. Tambahkan query dan bukti lain sesuai target tiap kriteria.

Jika perlu mengulang impor, kosongkan **hanya tabel staging yang terdampak** dan reset penomoran otomatis `raw_row_no` sebelum mengimpor ulang. Baris data pertama setelah header harus kembali bernomor `1`. Jalankan lagi Bagian B untuk memeriksa jumlah baris sebelum melanjutkan ke cleaning.

## Berkas yang dikumpulkan

Untuk memenuhi Basic, kumpulkan `README.md`, ketujuh CSV mentah dalam folder `data/`, ERD, dan script berikut:

- `sql/01_schema.sql` untuk membangun skema `core`.
- `sql/02_load.sql` untuk menyiapkan staging pada Bagian A dan memeriksa hasil impor pada Bagian B.
- `sql/03_cleaning.sql` untuk membersihkan data dan mengisi `core`.
- `sql/04_integrity_checks.sql` untuk memeriksa hasil pengolahan data.
- `analysis/query_01.sql` dan `analysis/query_02.sql` untuk analisis Basic.

Tambahkan berkas dan pemeriksaan sesuai target capaian:

- **Kriteria 3, Skilled:** buat `analysis/query_03.sql` dan `analysis/query_04.sql`. Untuk **Advanced**, tambahkan `analysis/query_05.sql`.
- **Kriteria 4, Skilled atau Advanced:** tambahkan pemeriksaan sesuai target di `sql/04_integrity_checks.sql`. Kewajiban pemeriksaan mengikuti target Kriteria 4, termasuk ketika file query terpisah belum wajib menurut target Kriteria 3.
- **Kriteria 5, Advanced:** buat `sql/05_optimization.sql` dan sertakan `evidence/explain_before.txt` serta `evidence/explain_after.txt`.

Kumpulkan seluruh pekerjaan dalam satu ZIP sesuai struktur dan nama berkas. Di `README.md` submission, dokumentasikan urutan eksekusi, cara menjalankan Bagian A dan Bagian B, pengaturan impor, dan target setiap kriteria agar reviewer dapat mengulang proses dari database kosong.