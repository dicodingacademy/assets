# Panduan Import CSV melalui DBeaver

Gunakan PostgreSQL dan DBeaver untuk memuat ketujuh CSV Fastsend. Simpan file di folder `data/` dan pertahankan isinya sebagaimana tersedia di paket. Untuk aturan cleaning, angka kontrol core, dan ketentuan penilaian, lihat [instruksi Submission Akhir](https://docs.google.com/document/d/1ZqGW_80YNvsc2rLcsLauJMv73OY87GcKRW2Qt4zV6m8/edit?tab=t.k8cp1s2wk98e).

## 1. Siapkan database dan tabel staging

1. Buat database PostgreSQL kosong khusus proyek Fastsend, lalu hubungkan DBeaver ke database tersebut. Pastikan SQL Editor menggunakan koneksi database Fastsend.
2. Jalankan `sql/01_schema.sql` yang sudah kamu buat.
3. Salin `starter/load.sql` dari paket sebagai `sql/02_load.sql` di folder submission kamu.
4. Buka `sql/02_load.sql` di SQL Editor DBeaver. Pilih dan jalankan **Bagian A** untuk membuat tujuh tabel staging. Kamu akan menjalankan **Bagian B** setelah semua CSV selesai diimpor.
5. Refresh **Database Navigator**, lalu pastikan ketujuh tabel tersedia di schema `staging`.

## 2. Impor CSV ke tabel staging

Ulangi langkah berikut untuk setiap CSV.

1. Di **Database Navigator**, klik kanan tabel tujuan pada schema `staging`, lalu pilih **Import Data** → **CSV**. Pilih file dengan nama yang sama dari folder `data/`. Misalnya, impor `data/customers.csv` ke `staging.customers`.
2. Gunakan pengaturan berikut.

   | Pengaturan | Nilai |
   |---|---|
   | Encoding | `UTF-8` |
   | Delimiter | Koma (`,`) |
   | Header | Baris pertama |
   | Quote | Tanda petik ganda (`"`) |

3. Periksa pratinjau data sebelum melanjutkan. Khusus `shipment_events.csv`, pastikan koma dan tanda petik di dalam `event_metadata` tetap terbaca sebagai bagian dari satu kolom.
4. Pilih tabel staging yang sudah dibuat sebagai tujuan impor. Cocokkan setiap header CSV dengan kolom tujuan berdasarkan nama. Biarkan `raw_row_no` tanpa pemetaan agar PostgreSQL mengisinya secara otomatis.
5. Nonaktifkan **Trim whitespaces**, transformasi nilai, penyaringan, dan deduplikasi. Pastikan opsi **skip errors** dan **ignore duplicates** juga nonaktif.
6. Pertahankan `N/A`, `unknown`, dan `-` sebagai teks saat impor. Untuk nilai kosong, siapkan proses cleaning yang dapat menangani SQL `NULL` maupun string kosong.
7. Impor setiap CSV **sekali** ke tabel staging yang kosong dan pertahankan urutan baris sumber. Nilai `raw_row_no` dipakai saat memilih baris di antara kandidat duplikat.

## 3. Periksa jumlah baris staging

Setelah ketujuh CSV selesai diimpor, lakukan commit jika koneksi menggunakan manual commit. Pilih dan jalankan **Bagian B** pada `sql/02_load.sql`, lalu cocokkan hasilnya dengan angka kontrol berikut.

| Tabel staging | Jumlah baris |
|---|---:|
| `staging.customers` | 510 |
| `staging.merchants` | 84 |
| `staging.couriers` | 40 |
| `staging.orders` | 2.470 |
| `staging.shipments` | 2.210 |
| `staging.shipment_events` | 8.900 |
| `staging.complaints` | 280 |
| **Total** | **14.494** |

Jika jumlah baris berbeda atau impor gagal sebagian, periksa file sumber, tabel tujuan, pengaturan CSV, dan pemetaan kolom. Sebelum mengulang impor, pastikan tabel staging yang bersangkutan kosong agar baris tidak bertambah dua kali. Jika ada baris yang sudah masuk, kosongkan hanya tabel yang perlu diulang, impor kembali CSV yang sesuai, lalu jalankan **Bagian B** lagi.

## 4. Lanjutkan ke cleaning dan validasi

Setelah jumlah baris **setiap tabel staging** sesuai dengan angka kontrol, jalankan `sql/03_cleaning.sql` mengikuti urutan pembersihan data di Tab 2. Lanjutkan dengan `sql/04_integrity_checks.sql`, lalu jalankan query analitik sesuai target Kriteria 3. Catat urutan eksekusi dan pengaturan impor yang kamu gunakan di `README.md` submission agar reviewer dapat mengulang prosesnya.