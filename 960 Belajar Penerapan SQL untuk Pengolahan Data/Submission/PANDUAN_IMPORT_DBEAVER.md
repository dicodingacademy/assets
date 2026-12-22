# Panduan Import CSV melalui DBeaver

Gunakan PostgreSQL dan DBeaver. Simpan tujuh CSV dalam folder `data/` tanpa mengubah isinya.

1. Buat database PostgreSQL kosong khusus proyek Fastsend, lalu hubungkan DBeaver ke database tersebut.
2. Jalankan `01_schema.sql` yang kamu buat melalui SQL Editor DBeaver.
3. Jalankan **BAGIAN A** pada starter `02_load.sql` untuk membuat tujuh tabel staging. Refresh Database Navigator dan pastikan tabel staging tersedia.
4. Untuk setiap tabel staging, klik kanan tabel → **Import Data** → **CSV**, lalu pilih CSV dengan nama yang sama dari folder `data/`.
5. Gunakan encoding **UTF-8**, delimiter **koma**, header pada **baris pertama**, dan quote **tanda petik ganda**. Periksa pratinjau data, terutama kolom `event_metadata` yang dapat berisi koma dan tanda petik.
6. Cocokkan setiap header CSV dengan kolom staging berdasarkan nama. **Jangan petakan `raw_row_no`**; PostgreSQL mengisinya otomatis.
7. Impor ke tabel staging yang sudah dibuat. Jangan membuat tabel baru dari hasil tebakan tipe data DBeaver. Matikan **Trim whitespaces**, transformasi nilai, penyaringan, dan deduplikasi. Jangan aktifkan **skip errors** atau **ignore duplicates**.
8. Pertahankan `N/A`, `unknown`, dan `-` sebagai teks. Proses cleaning harus siap menangani SQL `NULL` maupun string kosong. Jangan mengganti nilai mentah dengan nilai default saat import.
9. Impor setiap CSV **sekali** ke tabel staging yang kosong. Pertahankan urutan baris sumber karena `raw_row_no` dipakai saat memilih baris duplikat.
10. Commit jika koneksi memakai manual commit. Jalankan **BAGIAN B** pada `02_load.sql` untuk memeriksa jumlah baris staging.

| Tabel staging | Jumlah baris |
|---|---:|
| customers | 510 |
| merchants | 84 |
| couriers | 40 |
| orders | 2.470 |
| shipments | 2.210 |
| shipment_events | 8.900 |
| complaints | 280 |

Jika jumlah baris tidak sesuai atau import gagal sebagian, periksa pengaturan dan pratinjau CSV. Jangan langsung mengimpor ulang ke tabel yang sudah berisi data karena baris akan berlipat. Kosongkan **hanya tabel staging yang hendak diulang** secara sadar, lalu impor kembali CSV yang sesuai.

Setelah seluruh staging benar, jalankan `03_cleaning.sql`, `04_integrity_checks.sql`, dan query analitik sesuai urutan pada README submission milikmu.