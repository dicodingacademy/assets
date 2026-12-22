# Paket Awal Submission Fastsend

Paket ini berisi tujuh CSV mentah, starter SQL untuk membuat tabel staging, data dictionary, dan panduan impor. Baca [instruksi Submission Akhir](https://docs.google.com/document/d/1ZqGW_80YNvsc2rLcsLauJMv73OY87GcKRW2Qt4zV6m8/edit?tab=t.k8cp1s2wk98e) untuk melihat ketentuan pengerjaan dan penilaian.

## Isi paket

- `data/` berisi tujuh CSV mentah. Gunakan berkas tersebut tanpa mengubah isinya.
- `starter/load.sql` berisi **Bagian A** untuk membuat tujuh tabel staging dan **Bagian B** untuk memeriksa jumlah baris setelah impor. Salin file ini sebagai `sql/02_load.sql` di folder submission kamu.
- `DATA_DICTIONARY.md` menjelaskan kolom, tipe data, nilai yang diperbolehkan, dan hubungan antartabel.
- `PANDUAN_IMPORT_DBEAVER.md` menjelaskan pengaturan dan langkah impor CSV melalui DBeaver.

## Langkah awal

1. Baca instruksi submission dan data dictionary.
2. Buat database PostgreSQL kosong khusus untuk proyek Fastsend, lalu hubungkan DBeaver ke database tersebut.
3. Rancang ERD dan tulis `sql/01_schema.sql`. Jalankan script itu melalui SQL Editor DBeaver.
4. Salin `starter/load.sql` sebagai `sql/02_load.sql` di folder submission kamu. Jalankan **Bagian A** untuk membuat tujuh tabel `staging`, lalu refresh Database Navigator dan pastikan ketujuh tabel tersedia.
5. Impor setiap CSV dari folder `data/` ke tabel staging yang sesuai melalui fitur **Import Data** di DBeaver. Ikuti pengaturan dan pemetaan kolom di `PANDUAN_IMPORT_DBEAVER.md`. Impor setiap CSV sekali ke tabel yang kosong dan pertahankan urutan baris sumber. PostgreSQL akan mengisi `raw_row_no` secara otomatis, jadi lewati kolom tersebut saat memetakan kolom CSV.
6. Setelah ketujuh CSV selesai diimpor, lakukan commit jika koneksi menggunakan manual commit. Jalankan **Bagian B** pada `sql/02_load.sql` dan cocokkan jumlah baris setiap tabel staging dengan angka kontrol.
7. Setelah jumlah baris staging sesuai, jalankan `sql/03_cleaning.sql`, lalu `sql/04_integrity_checks.sql`. Setelah pemeriksaan selesai, jalankan query analitik sesuai target Kriteria 3.

## Berkas yang dikumpulkan

Buat ERD, `sql/01_schema.sql`, `sql/03_cleaning.sql`, `sql/04_integrity_checks.sql`, berkas query analitik sesuai target Kriteria 3, dan `README.md` submission. Sertakan juga salinan starter sebagai `sql/02_load.sql` serta ketujuh CSV mentah di folder `data/`.

Jika menargetkan **Advanced pada Kriteria 5**, sertakan `sql/05_optimization.sql` serta bukti `EXPLAIN ANALYZE` sebelum dan sesudah optimisasi sesuai instruksi submission.

Kumpulkan hasil akhir dalam satu ZIP. Ikuti struktur folder dan nama berkas yang ditetapkan di Tab 2. Jangan sertakan paket kunci jawaban atau mengubah ketujuh CSV mentah.