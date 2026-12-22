-- Phase 2: Bronze Layer DDL for Delhivery Raw Logistics Logs
-- Matches the 24-column raw CSV schema (~144,867 segment/checkpoint rows).

DROP TABLE IF EXISTS raw_trips;

CREATE TABLE raw_trips (
    data TEXT,
    trip_creation_time TEXT,
    route_schedule_uuid TEXT,
    route_type TEXT,
    trip_uuid TEXT,
    source_center TEXT,
    source_name TEXT,
    destination_center TEXT,
    destination_name TEXT,
    od_start_time TEXT,
    od_end_time TEXT,
    start_scan_to_end_scan DOUBLE PRECISION,
    is_cutoff BOOLEAN,
    cutoff_factor INTEGER,
    cutoff_timestamp TEXT,
    actual_distance_to_destination DOUBLE PRECISION,
    actual_time DOUBLE PRECISION,
    osrm_time DOUBLE PRECISION,
    osrm_distance DOUBLE PRECISION,
    factor DOUBLE PRECISION,
    segment_actual_time DOUBLE PRECISION,
    segment_osrm_time DOUBLE PRECISION,
    segment_osrm_distance DOUBLE PRECISION,
    segment_factor DOUBLE PRECISION
);
