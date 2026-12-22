# Data Dictionary Fastsend

Dataset Fastsend terdiri dari tujuh CSV mentah di folder `data/`. Saat impor, seluruh kolom dari CSV ditampung sebagai `TEXT` di tabel `staging`. PostgreSQL mengisi `raw_row_no` secara otomatis untuk menandai urutan baris sumber. Kolom tersebut tidak terdapat di CSV.

Tipe data dan aturan di bawah berlaku untuk tabel `core` setelah cleaning. Kolom yang ditandai **wajib** harus memiliki nilai di `core`. Jika kolom **boleh kosong**, nilai yang tidak tersedia dapat disimpan sebagai SQL `NULL` sesuai aturan kolom tersebut.

Lihat [instruksi Submission Akhir di Tab 2](https://docs.google.com/document/d/1ZqGW_80YNvsc2rLcsLauJMv73OY87GcKRW2Qt4zV6m8/edit?tab=t.k8cp1s2wk98e) untuk urutan cleaning, aturan pemilihan duplikat, angka kontrol, dan spesifikasi query analitik.

## `customers.csv`

Satu baris di `core.customers` mewakili satu pelanggan.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `customer_id` | `VARCHAR(12)` | ID pelanggan. Wajib, unik, dan menjadi primary key. |
| `full_name` | `VARCHAR(100)` | Nama lengkap pelanggan. Wajib. |
| `email` | `VARCHAR(150)` | Alamat email. Wajib dan unik setelah normalisasi. |
| `phone_number` | `VARCHAR(25)` | Nomor telepon. Boleh kosong. |
| `city` | `VARCHAR(60)` | Kota domisili pelanggan. Wajib. |
| `registered_at` | `TIMESTAMP` | Waktu registrasi pelanggan. Wajib. |

## `merchants.csv`

Satu baris di `core.merchants` mewakili satu merchant.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `merchant_id` | `VARCHAR(12)` | ID merchant. Wajib, unik, dan menjadi primary key. |
| `merchant_name` | `VARCHAR(120)` | Nama merchant. Wajib. |
| `merchant_category` | `VARCHAR(50)` | Kategori merchant. Wajib. Nilai yang valid adalah `food_beverage`, `fashion`, `electronics`, `health_beauty`, atau `home_living`. |
| `city` | `VARCHAR(60)` | Kota merchant. Wajib. |
| `joined_at` | `DATE` | Tanggal merchant bergabung. Wajib. |
| `status` | `VARCHAR(20)` | Status merchant. Wajib. Nilai yang valid adalah `active` atau `inactive`. |

## `couriers.csv`

Satu baris di `core.couriers` mewakili satu mitra kurir.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `courier_id` | `VARCHAR(12)` | ID kurir. Wajib, unik, dan menjadi primary key. |
| `courier_name` | `VARCHAR(100)` | Nama kurir. Wajib. |
| `service_level` | `VARCHAR(20)` | Jenis layanan. Wajib. Nilai yang valid adalah `regular`, `same_day`, atau `instant`. |
| `joined_at` | `DATE` | Tanggal kurir bergabung. Wajib. |
| `status` | `VARCHAR(20)` | Status kurir. Wajib. Nilai yang valid adalah `active` atau `inactive`. |

## `orders.csv`

Satu baris di `core.orders` mewakili satu pesanan. Setiap pesanan terhubung ke satu pelanggan dan satu merchant.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `order_id` | `VARCHAR(14)` | ID pesanan. Wajib, unik, dan menjadi primary key. |
| `customer_id` | `VARCHAR(12)` | ID pelanggan. Wajib merujuk ke `core.customers.customer_id`. |
| `merchant_id` | `VARCHAR(12)` | ID merchant. Wajib merujuk ke `core.merchants.merchant_id`. |
| `order_created_at` | `TIMESTAMP` | Waktu pesanan dibuat. Wajib. |
| `promised_delivery_at` | `TIMESTAMP` | Waktu pengiriman yang dijanjikan. Wajib untuk pesanan selain `cancelled`. Boleh kosong jika `order_status = 'cancelled'`. |
| `destination_city` | `VARCHAR(60)` | Kota tujuan pesanan. Wajib. Kolom ini digunakan untuk analisis keterlambatan berdasarkan kota tujuan. |
| `order_status` | `VARCHAR(20)` | Status pesanan. Wajib. Nilai yang valid adalah `created`, `processed`, `shipped`, `completed`, atau `cancelled`. |
| `order_amount` | `NUMERIC(14,2)` | Nilai pesanan. Wajib dan tidak boleh negatif. |

## `shipments.csv`

Satu baris di `core.shipments` mewakili satu pengiriman. Setiap pengiriman terhubung ke satu pesanan dan satu kurir. Satu pesanan dapat memiliki paling banyak satu pengiriman.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `shipment_id` | `VARCHAR(14)` | ID pengiriman. Wajib, unik, dan menjadi primary key. |
| `order_id` | `VARCHAR(14)` | ID pesanan. Wajib, unik, dan merujuk ke `core.orders.order_id`. |
| `courier_id` | `VARCHAR(12)` | ID kurir. Wajib merujuk ke `core.couriers.courier_id`. |
| `picked_up_at` | `TIMESTAMP` | Waktu paket diambil. Boleh kosong jika pengiriman belum diproses. Wajib untuk pengiriman berstatus `delivered`. |
| `delivered_at` | `TIMESTAMP` | Waktu paket terkirim. Boleh kosong jika pengiriman belum selesai. Wajib untuk pengiriman berstatus `delivered`. Jika terisi, waktunya tidak boleh lebih awal daripada `picked_up_at`. |
| `shipment_status` | `VARCHAR(20)` | Status pengiriman. Wajib. Nilai yang valid adalah `pending`, `picked_up`, `in_transit`, `delivered`, `returned`, atau `lost`. |
| `shipping_fee` | `NUMERIC(12,2)` | Biaya pengiriman. Wajib dan tidak boleh negatif. |

Pengiriman dihitung sebagai **completed shipment** jika statusnya `delivered` serta `picked_up_at` dan `delivered_at` valid. Completed shipment dihitung sebagai **late shipment** jika `delivered_at` lebih besar daripada `promised_delivery_at` pada pesanan terkait.

## `shipment_events.csv`

Satu baris di `core.shipment_events` mewakili satu event pada suatu pengiriman. Satu pengiriman dapat memiliki banyak event.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `event_id` | `VARCHAR(16)` | ID event. Wajib, unik, dan menjadi primary key. |
| `shipment_id` | `VARCHAR(14)` | ID pengiriman. Wajib merujuk ke `core.shipments.shipment_id`. |
| `event_time` | `TIMESTAMP` | Waktu event terjadi. Wajib. |
| `event_status` | `VARCHAR(20)` | Status pengiriman pada saat event terjadi. Wajib. Nilai yang valid adalah `pending`, `picked_up`, `in_transit`, `out_for_delivery`, `delivered`, `returned`, atau `lost`. |
| `hub_city` | `VARCHAR(60)` | Kota hub tempat event tercatat. Boleh kosong. |
| `event_metadata` | `JSONB` | Metadata event. Boleh kosong. Jika terisi setelah normalisasi, nilainya harus dapat dikonversi menjadi `JSONB` yang valid. |

Kombinasi `shipment_id`, `event_time`, dan `event_status` adalah **business key** dan harus unik di `core.shipment_events` setelah cleaning. `event_time` tidak boleh lebih awal daripada `order_created_at` pada pesanan terkait. Untuk pengiriman yang sudah selesai, `event_time` juga tidak boleh lebih akhir daripada `delivered_at`.

## `complaints.csv`

Satu baris di `core.complaints` mewakili satu keluhan. Satu pesanan dapat memiliki lebih dari satu keluhan.

| Kolom | Tipe core | Aturan |
|---|---|---|
| `complaint_id` | `VARCHAR(14)` | ID keluhan. Wajib, unik, dan menjadi primary key. |
| `order_id` | `VARCHAR(14)` | ID pesanan terkait. Wajib merujuk ke `core.orders.order_id`. |
| `complaint_created_at` | `TIMESTAMP` | Waktu keluhan dibuat. Wajib. |
| `complaint_category` | `VARCHAR(40)` | Kategori keluhan. Boleh kosong. Jika terisi, nilai yang valid adalah `late_delivery`, `damaged_item`, `lost_item`, `courier_service`, atau `other`. |
| `complaint_status` | `VARCHAR(20)` | Status keluhan. Wajib. Nilai yang valid adalah `open`, `investigating`, `resolved`, atau `closed`. |
| `resolved_at` | `TIMESTAMP` | Waktu keluhan diselesaikan. Wajib untuk status `resolved` atau `closed`. Jika terisi, waktunya tidak boleh lebih awal daripada `complaint_created_at`. |
| `resolution_note` | `TEXT` | Catatan penyelesaian keluhan. Boleh kosong. |

## Catatan cleaning

- Pertahankan isi CSV dan nilai mentah saat impor. Lakukan normalisasi dan konversi melalui `sql/03_cleaning.sql`.
- Rapikan spasi pada kolom teks biasa dan seragamkan kapitalisasi kota, kategori, dan status. Nilai kosong tersamarkan seperti `N/A`, `unknown`, dan `-` dapat dinormalisasi menjadi SQL `NULL`. Setelah itu, periksa kembali aturan kolom wajib dan kolom yang boleh kosong.
- Kenali format tanggal, timestamp, dan nilai uang sebelum melakukan konversi. Contoh dari CSV antara lain tanggal `2025-03-10`, timestamp `2026-06-05 11:24:04`, dan nilai `Rp 1.126.000` yang dikonversi menjadi `1126000`. Nilai waktu seperti `31/31/2026 25:61` gagal dikonversi dan barisnya harus dikeluarkan dari `core`.
- Pada `event_metadata`, pertahankan isi JSON, termasuk spasi di dalam nilai string. Nilai kosong atau nilai kosong tersamarkan boleh menjadi SQL `NULL`.
- Ikuti urutan di Tab 2 untuk memilih kandidat primary key, memvalidasi nilai dan relasi ke tabel induk, lalu melakukan deduplikasi tambahan jika berlaku. Pastikan referensi menunjuk ke baris induk yang sudah lolos ke `core` sebelum memasukkan baris tabel anak.