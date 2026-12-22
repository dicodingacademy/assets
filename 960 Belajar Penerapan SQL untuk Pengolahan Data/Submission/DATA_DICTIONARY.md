# Data Dictionary Fastsend

Dataset terdiri dari tujuh CSV mentah. Jangan mengubah isi CSV. Saat import, seluruh kolom sumber ditampung sebagai `TEXT` di tabel staging; tipe di bawah adalah acuan untuk tabel core setelah cleaning. `raw_row_no` dibuat otomatis pada staging dan bukan kolom CSV.

## customers.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| customer_id | VARCHAR(12) | ID pelanggan; wajib, unik, primary key |
| full_name | VARCHAR(100) | Nama pelanggan; wajib |
| email | VARCHAR(150) | Email; wajib, unik setelah normalisasi |
| phone_number | VARCHAR(25) | Nomor telepon; boleh kosong |
| city | VARCHAR(60) | Kota domisili; wajib |
| registered_at | TIMESTAMP | Waktu registrasi; wajib |

## merchants.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| merchant_id | VARCHAR(12) | ID merchant; wajib, unik, primary key |
| merchant_name | VARCHAR(120) | Nama merchant; wajib |
| merchant_category | VARCHAR(50) | `food_beverage`, `fashion`, `electronics`, `health_beauty`, atau `home_living` |
| city | VARCHAR(60) | Kota merchant; wajib |
| joined_at | DATE | Tanggal bergabung; wajib |
| status | VARCHAR(20) | `active` atau `inactive` |

## couriers.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| courier_id | VARCHAR(12) | ID kurir; wajib, unik, primary key |
| courier_name | VARCHAR(100) | Nama kurir; wajib |
| service_level | VARCHAR(20) | `regular`, `same_day`, atau `instant` |
| joined_at | DATE | Tanggal bergabung; wajib |
| status | VARCHAR(20) | `active` atau `inactive` |

## orders.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| order_id | VARCHAR(14) | ID pesanan; wajib, unik, primary key |
| customer_id | VARCHAR(12) | Wajib merujuk ke `customers.customer_id` |
| merchant_id | VARCHAR(12) | Wajib merujuk ke `merchants.merchant_id` |
| order_created_at | TIMESTAMP | Waktu pesanan dibuat; wajib |
| promised_delivery_at | TIMESTAMP | Janji pengiriman; boleh kosong untuk pesanan `cancelled` |
| destination_city | VARCHAR(60) | Kota tujuan; wajib |
| order_status | VARCHAR(20) | `created`, `processed`, `shipped`, `completed`, atau `cancelled` |
| order_amount | NUMERIC(14,2) | Nilai pesanan; wajib dan tidak negatif |

## shipments.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| shipment_id | VARCHAR(14) | ID pengiriman; wajib, unik, primary key |
| order_id | VARCHAR(14) | Wajib merujuk ke `orders.order_id`; paling banyak satu shipment per order |
| courier_id | VARCHAR(12) | Wajib merujuk ke `couriers.courier_id` |
| picked_up_at | TIMESTAMP | Waktu pickup; boleh kosong untuk pengiriman yang belum diproses |
| delivered_at | TIMESTAMP | Waktu terkirim; boleh kosong jika pengiriman belum selesai |
| shipment_status | VARCHAR(20) | `pending`, `picked_up`, `in_transit`, `delivered`, `returned`, atau `lost` |
| shipping_fee | NUMERIC(12,2) | Biaya kirim; wajib dan tidak negatif |

Shipment `delivered` harus memiliki waktu pickup dan delivery yang valid. `delivered_at` tidak boleh lebih awal daripada `picked_up_at`.

## shipment_events.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| event_id | VARCHAR(16) | ID event; wajib, unik, primary key |
| shipment_id | VARCHAR(14) | Wajib merujuk ke `shipments.shipment_id` |
| event_time | TIMESTAMP | Waktu event; wajib |
| event_status | VARCHAR(20) | `pending`, `picked_up`, `in_transit`, `out_for_delivery`, `delivered`, `returned`, atau `lost` |
| hub_city | VARCHAR(60) | Kota hub; boleh kosong |
| event_metadata | JSONB | Metadata JSON; boleh kosong, tetapi jika terisi harus berupa JSON yang valid |

Kombinasi `shipment_id`, `event_time`, dan `event_status` adalah business key. Event tidak boleh terjadi sebelum order dibuat atau setelah shipment selesai dikirim.

## complaints.csv

| Kolom | Tipe core | Aturan |
|---|---|---|
| complaint_id | VARCHAR(14) | ID keluhan; wajib, unik, primary key |
| order_id | VARCHAR(14) | Wajib merujuk ke `orders.order_id` |
| complaint_created_at | TIMESTAMP | Waktu keluhan dibuat; wajib |
| complaint_category | VARCHAR(40) | `late_delivery`, `damaged_item`, `lost_item`, `courier_service`, atau `other`; boleh kosong |
| complaint_status | VARCHAR(20) | `open`, `investigating`, `resolved`, atau `closed` |
| resolved_at | TIMESTAMP | Wajib untuk keluhan `resolved` atau `closed`; tidak boleh lebih awal daripada `complaint_created_at` |
| resolution_note | TEXT | Catatan penyelesaian; boleh kosong |

## Catatan cleaning

Data mentah dapat mengandung spasi berlebih, kapitalisasi yang tidak konsisten, tanggal dan angka dengan format berbeda, nilai kosong tersamarkan seperti `N/A`, `unknown`, atau `-`, duplikat, relasi yang tidak valid, serta nilai yang melanggar aturan bisnis. Tangani kondisi tersebut pada proses cleaning, bukan dengan mengubah CSV.