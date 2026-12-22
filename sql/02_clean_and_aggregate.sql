-- Phase 3: Silver Layer ELT (PostgreSQL)
-- Filters invalid rows, removes leakage columns, collapses segment logs
-- in two steps (leg-level MAX -> trip-level SUM), and engineers features.

DROP TABLE IF EXISTS curated_trips;

CREATE TABLE curated_trips AS
WITH leg_level AS (
    -- Step 1: Collapse checkpoint rows to 1 row per (trip_uuid, source_center, destination_center)
    SELECT
        trip_uuid,
        source_center,
        destination_center,
        MIN(trip_creation_time::timestamp) AS leg_creation_time,
        MAX(route_type) AS route_type,
        MAX(source_name) AS source_name,
        MAX(destination_name) AS destination_name,
        MAX(actual_time) AS leg_actual_time,
        MAX(osrm_time) AS leg_osrm_time,
        MAX(osrm_distance) AS leg_osrm_distance,
        MAX(actual_distance_to_destination) AS leg_actual_distance
    FROM raw_trips
    WHERE source_name IS NOT NULL
      AND destination_name IS NOT NULL
      AND actual_time > 0
      AND osrm_time > 0
      AND osrm_distance > 0
      AND actual_distance_to_destination > 0
    GROUP BY trip_uuid, source_center, destination_center
),
trip_level AS (
    -- Step 2: Collapse legs to 1 row per trip_uuid
    SELECT
        trip_uuid,
        MIN(leg_creation_time) AS trip_creation_time,
        MAX(route_type) AS route_type,
        (ARRAY_AGG(source_name ORDER BY leg_creation_time ASC))[1] AS trip_source_name,
        (ARRAY_AGG(destination_name ORDER BY leg_creation_time DESC))[1] AS trip_destination_name,
        SUM(leg_actual_time) AS actual_time,
        SUM(leg_osrm_time) AS osrm_time,
        SUM(leg_osrm_distance) AS osrm_distance,
        SUM(leg_actual_distance) AS actual_distance_to_destination
    FROM leg_level
    GROUP BY trip_uuid
)
SELECT
    trip_uuid,
    route_type,
    osrm_time,
    osrm_distance,
    actual_distance_to_destination,
    EXTRACT(HOUR FROM trip_creation_time)::INT AS creation_hour,
    CASE
        WHEN EXTRACT(DOW FROM trip_creation_time) IN (0, 6) THEN 1
        ELSE 0
    END AS is_weekend,
    CASE
        WHEN TRIM(SUBSTRING(TRIM(trip_source_name) FROM '\(([^()]+)\)$'))
           = TRIM(SUBSTRING(TRIM(trip_destination_name) FROM '\(([^()]+)\)$'))
        THEN 1 ELSE 0
    END AS is_same_state,
    (osrm_distance / NULLIF(osrm_time, 0))::FLOAT AS avg_osrm_speed,
    actual_time
FROM trip_level;
