# Paket Awal Submission Fastsend

Paket ini berisi dataset mentah, starter tabel staging, data dictionary, dan panduan import. Baca [instruksi Submission Akhir Kelas SQL Lanjutan](https://docs.google.com/document/d/1ZqGW_80YNvsc2rLcsLauJMv73OY87GcKRW2Qt4zV6m8/edit) untuk ketentuan pengerjaan dan penilaian.

## Isi paket

- `data/`: tujuh CSV mentah. Jangan mengubah isinya.
- `starter/02_load.sql`: buat tabel staging melalui BAGIAN A dan periksa jumlah hasil import melalui BAGIAN B.
- `DATA_DICTIONARY.md`: acuan kolom, tipe data, domain nilai, dan hubungan antartabel.
- `PANDUAN_IMPORT_DBEAVER.md`: langkah import CSV melalui DBeaver.

## Langkah awal

1. Baca instruksi submission dan data dictionary.
2. Buat database PostgreSQL kosong untuk proyek ini.
3. Rancang ERD dan tulis `01_schema.sql`.
4. Jalankan BAGIAN A pada starter `02_load.sql`, lalu impor seluruh CSV ke staging melalui DBeaver sesuai panduan.
5. Jalankan BAGIAN B untuk memeriksa jumlah baris mentah.
6. Kerjakan cleaning, pemeriksaan integritas, dan query analitik sesuai target capaianmu.

Kamu perlu membuat sendiri ERD, `01_schema.sql`, `03_cleaning.sql`, `04_integrity_checks.sql`, berkas query analitik, dan `README.md` submission. Jika menargetkan Advanced pada Kriteria 5, buat juga berkas optimisasi dan bukti `EXPLAIN ANALYZE` sesuai instruksi submission.

Kumpulkan hasil akhir dengan struktur ZIP dan nama berkas yang ditetapkan dalam dokumen submission. Jangan sertakan paket kunci jawaban atau mengubah tujuh CSV mentah.