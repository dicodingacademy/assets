# Panduan Import CSV melalui DBeaver

Panduan ini membantu Anda mengimpor ketujuh CSV Fastsend ke PostgreSQL melalui DBeaver. Gunakan file dari folder `data/` dan pertahankan isi serta urutan barisnya. Lihat Instruksi Submission Akhir untuk urutan cleaning, angka kontrol `core`, dan ketentuan penilaian.

## 1. Siapkan database dan buat `02_load.sql`

1. Buat database PostgreSQL kosong khusus proyek Fastsend, lalu hubungkan DBeaver ke database tersebut. Pastikan SQL Editor dan tujuan impor menggunakan database yang sama.
2. Buat dan jalankan `sql/01_schema.sql` untuk menyiapkan skema `core`.
3. **Buat `sql/02_load.sql`.** Pisahkan isinya menjadi **Bagian A** untuk membuat staging dan **Bagian B** untuk memeriksa jumlah baris hasil impor. Kedua bagian harus bisa dijalankan secara terpisah.

### Bagian A — Membuat staging

- Buat schema `staging` dan tujuh tabel yang namanya sama dengan nama file CSV tanpa ekstensi. Misalnya, `customers.csv` dipetakan ke `staging.customers`.
- Gunakan nama kolom sesuai header CSV dan tipe `TEXT` untuk seluruh kolom sumber.
- Tambahkan `raw_row_no` yang diisi otomatis oleh PostgreSQL. Saat CSV diimpor ke tabel kosong sesuai urutan sumber, baris data pertama setelah header harus mendapat nomor `1`, baris berikutnya `2`, dan seterusnya.

Jalankan Bagian A melalui SQL Editor DBeaver. Refresh **Database Navigator** dan pastikan ketujuh tabel staging tersedia sebelum mulai mengimpor CSV.

### Bagian B — Memeriksa hasil impor

Tulis query yang menampilkan nama setiap sumber dan jumlah baris aktual pada tabel staging. Jalankan bagian ini setelah seluruh CSV selesai diimpor dan transaksi impor sudah di-commit jika koneksi menggunakan manual commit.

## 2. Impor CSV ke tabel staging

Ulangi langkah berikut untuk setiap CSV.

1. Di **Database Navigator**, klik kanan tabel tujuan pada schema `staging`, lalu pilih **Import Data** → **CSV**. Pilih file dengan nama yang sama dari folder `data/`.
2. Gunakan pengaturan berikut.

   | Pengaturan | Nilai |
   |---|---|
   | Encoding | `UTF-8` |
   | Delimiter | Koma (`,`) |
   | Header | Baris pertama |
   | Quote | Tanda petik ganda (`"`) |

3. Periksa pratinjau data. Khusus `shipment_events.csv`, pastikan koma dan tanda petik di dalam `event_metadata` tetap terbaca sebagai bagian dari satu kolom.
4. Gunakan tabel staging yang sudah dibuat sebagai tujuan impor. Petakan setiap header CSV ke kolom yang sesuai berdasarkan nama. **Biarkan `raw_row_no` tanpa pemetaan** agar PostgreSQL mengisinya otomatis.
5. Nonaktifkan **Trim whitespaces**, transformasi nilai, penyaringan, dan deduplikasi. Pastikan opsi **skip errors** dan **ignore duplicates** juga nonaktif. Pertahankan `N/A`, `unknown`, dan tanda hubung (`-`) sebagai teks saat impor. Proses cleaning harus dapat menangani SQL `NULL` maupun string kosong.
6. Impor setiap CSV sekali ke tabel staging yang kosong. Pertahankan urutan baris sumber karena `raw_row_no` dipakai untuk menelusuri data dan memilih baris ketika ada duplikat.

## 3. Periksa jumlah baris staging

Setelah ketujuh CSV selesai diimpor, lakukan **commit jika koneksi menggunakan manual commit**. Setelah itu, pilih dan jalankan **Bagian B** pada `sql/02_load.sql`. Cocokkan jumlah baris **setiap tabel** dengan angka kontrol berikut.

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

## 4. Ulangi impor jika diperlukan

Jika jumlah baris berbeda atau impor gagal sebagian, periksa file sumber, tabel tujuan, pengaturan CSV, dan pemetaan kolom. Sebelum mengimpor ulang:

1. Kosongkan **hanya tabel staging yang terdampak**.
2. **Reset penomoran otomatis `raw_row_no`** pada tabel itu. Jika Anda memakai kolom identity PostgreSQL milik tabel tersebut, Anda dapat mengosongkan tabel sekaligus mereset penomorannya dengan `TRUNCATE TABLE ... RESTART IDENTITY`. Gunakan nama tabel `staging` yang benar dan pastikan mekanisme penomoran memulai dari `1`.
3. Impor kembali CSV ke tabel yang sudah kosong dengan urutan sumber yang sama. Periksa bahwa baris data pertama setelah header memperoleh `raw_row_no = 1`.
4. Lakukan commit jika diperlukan, lalu jalankan lagi **Bagian B**. Lanjutkan hanya setelah jumlah setiap tabel sesuai angka kontrol.

## 5. Lanjutkan ke cleaning dan validasi

Setelah seluruh jumlah staging sesuai, buat dan jalankan `sql/03_cleaning.sql` mengikuti **Urutan Pembersihan Data**. Setelah tabel `core` terisi, buat dan jalankan `sql/04_integrity_checks.sql` sesuai target Kriteria 4. Setelah itu, jalankan query analitik sesuai target Kriteria 3.

Catat cara menjalankan Bagian A dan Bagian B, pengaturan impor, serta urutan eksekusi script dalam `README.md` submission agar reviewer dapat mengulang proses dari database kosong.