/* FASTSEND — PostgreSQL + DBeaver
BAGIAN A: Jalankan sebelum import. Membuat staging, tidak mengimpor CSV.
Tidak menghapus data yang sudah ada. Gunakan database proyek khusus.
Jika tabel sudah ada, verifikasi struktur dan jumlah baris sebelum import ulang.
*/
BEGIN;
CREATE SCHEMA IF NOT EXISTS staging;


CREATE TABLE IF NOT EXISTS staging.customers (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id TEXT,
    full_name TEXT,
    email TEXT,
    phone_number TEXT,
    city TEXT,
    registered_at TEXT
);

CREATE TABLE IF NOT EXISTS staging.merchants (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    merchant_id TEXT,
    merchant_name TEXT,
    merchant_category TEXT,
    city TEXT,
    joined_at TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS staging.couriers (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    courier_id TEXT,
    courier_name TEXT,
    service_level TEXT,
    joined_at TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS staging.orders (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id TEXT,
    customer_id TEXT,
    merchant_id TEXT,
    order_created_at TEXT,
    promised_delivery_at TEXT,
    destination_city TEXT,
    order_status TEXT,
    order_amount TEXT
);

CREATE TABLE IF NOT EXISTS staging.shipments (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    shipment_id TEXT,
    order_id TEXT,
    courier_id TEXT,
    picked_up_at TEXT,
    delivered_at TEXT,
    shipment_status TEXT,
    shipping_fee TEXT
);

CREATE TABLE IF NOT EXISTS staging.shipment_events (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id TEXT,
    shipment_id TEXT,
    event_time TEXT,
    event_status TEXT,
    hub_city TEXT,
    event_metadata TEXT
);

CREATE TABLE IF NOT EXISTS staging.complaints (
    raw_row_no BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    complaint_id TEXT,
    order_id TEXT,
    complaint_created_at TEXT,
    complaint_category TEXT,
    complaint_status TEXT,
    resolved_at TEXT,
    resolution_note TEXT
);


COMMIT;

/* BAGIAN B: Jalankan HANYA setelah tujuh CSV diimpor melalui Import Data.
Jika seluruh file dijalankan sebelum import, hitungan 0 adalah normal.
Setiap kolom CSV dipetakan berdasarkan nama. raw_row_no tidak diimpor:
biarkan PostgreSQL menghasilkan identity otomatis. Jangan trim/bersihkan saat import.
*/
SELECT 'customers.csv' AS source_file, COUNT(*) AS raw_rows
FROM staging.customers
UNION ALL
SELECT 'merchants.csv', COUNT(*) FROM staging.merchants
UNION ALL
SELECT 'couriers.csv', COUNT(*) FROM staging.couriers
UNION ALL
SELECT 'orders.csv', COUNT(*) FROM staging.orders
UNION ALL
SELECT 'shipments.csv', COUNT(*) FROM staging.shipments
UNION ALL
SELECT 'shipment_events.csv', COUNT(*) FROM staging.shipment_events
UNION ALL
SELECT 'complaints.csv', COUNT(*) FROM staging.complaints
ORDER BY source_file;


