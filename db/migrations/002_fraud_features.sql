-- Migration 002: columns the fraud model needs.
-- Already included in db/init.sql for fresh databases.
-- To apply to an existing database (PowerShell, from the project folder):
--   Get-Content db\migrations\002_fraud_features.sql | docker exec -i claims-db psql -U claims -d claims

ALTER TABLE users
    ADD COLUMN IF NOT EXISTS date_of_birth DATE,
    ADD COLUMN IF NOT EXISTS address_changed_at DATE;

ALTER TABLE policies
    ADD COLUMN IF NOT EXISTS vehicle_category TEXT
        CHECK (vehicle_category IN ('Sedan', 'Sport', 'Utility'));

ALTER TABLE claims
    ADD COLUMN IF NOT EXISTS accident_area TEXT CHECK (accident_area IN ('Urban', 'Rural')),
    ADD COLUMN IF NOT EXISTS fault TEXT CHECK (fault IN ('Policy Holder', 'Third Party')),
    ADD COLUMN IF NOT EXISTS police_report_filed BOOLEAN,
    ADD COLUMN IF NOT EXISTS witness_present BOOLEAN;
