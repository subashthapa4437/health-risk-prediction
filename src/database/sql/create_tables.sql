/*
MySQL Table Schema

Database:
health_risk_db

Purpose:
This schema stores the final hourly health risk dataset in a relational
database using simple table names.

Tables:
- users
- dates
- hours
- daily_health_context
- hourly_behavior
*/

SET FOREIGN_KEY_CHECKS = 0;

DROP TABLE IF EXISTS hourly_behavior;
DROP TABLE IF EXISTS daily_health_context;
DROP TABLE IF EXISTS weather_context;
DROP TABLE IF EXISTS hours;
DROP TABLE IF EXISTS dates;
DROP TABLE IF EXISTS users;

SET FOREIGN_KEY_CHECKS = 1;


-- ============================================================
-- USERS TABLE
-- ============================================================

CREATE TABLE users (
    user_id BIGINT PRIMARY KEY
);


-- ============================================================
-- DATES TABLE
-- ============================================================

CREATE TABLE dates (
    date_key INT PRIMARY KEY,
    activity_date DATE NOT NULL UNIQUE,
    day_of_week VARCHAR(20) NOT NULL,
    is_weekend TINYINT NOT NULL,
    CHECK (is_weekend IN (0, 1))
);


-- ============================================================
-- HOURS TABLE
-- ============================================================

CREATE TABLE hours (
    hour_key INT PRIMARY KEY,
    hour_of_day TINYINT NOT NULL UNIQUE,
    time_period VARCHAR(20) NOT NULL
);

-- ============================================================
-- WEATHER CONTEXT TABLE
-- ============================================================

CREATE TABLE weather_context (
    weather_context_id INT AUTO_INCREMENT PRIMARY KEY,

    date_key INT NOT NULL,
    temperature_c DOUBLE,
    humidity_percent DOUBLE,
    pressure_hpa DOUBLE,
    wind_speed_mps DOUBLE,
    weather_condition VARCHAR(100),

    heat_risk_flag TINYINT,
    humidity_risk_flag TINYINT,
    wind_risk_flag TINYINT,
    rain_flag TINYINT,
    weather_risk_score DOUBLE,

    CONSTRAINT uq_weather_context UNIQUE (date_key),

    CONSTRAINT chk_heat_risk CHECK (heat_risk_flag IN (0, 1)),
    CONSTRAINT chk_humidity_risk CHECK (humidity_risk_flag IN (0, 1)),
    CONSTRAINT chk_wind_risk CHECK (wind_risk_flag IN (0, 1)),
    CONSTRAINT chk_rain_flag CHECK (rain_flag IN (0, 1)),

    CONSTRAINT fk_weather_date
        FOREIGN KEY (date_key)
        REFERENCES dates(date_key)
);

-- ============================================================
-- DAILY HEALTH CONTEXT TABLE
-- ============================================================

CREATE TABLE daily_health_context (
    daily_context_id INT AUTO_INCREMENT PRIMARY KEY,

    user_id BIGINT NOT NULL,
    date_key INT NOT NULL,

    daily_total_steps DOUBLE,
    daily_calories DOUBLE,
    daily_sedentary_minutes DOUBLE,
    daily_active_minutes DOUBLE,

    very_active_minutes DOUBLE,
    fairly_active_minutes DOUBLE,
    lightly_active_minutes DOUBLE,

    total_time_in_bed DOUBLE,
    total_minutes_asleep DOUBLE,
    sleep_efficiency DOUBLE,
    sleep_hours DOUBLE,
    sedentary_hours DOUBLE,

    screen_time_hours DOUBLE,
    caffeine_intake DOUBLE,
    stress_level DOUBLE,

    fatigue TINYINT,
    headache TINYINT,
    mild_illness TINYINT,

    CONSTRAINT chk_fatigue CHECK (fatigue IN (0, 1)),
    CONSTRAINT chk_headache CHECK (headache IN (0, 1)),
    CONSTRAINT chk_mild_illness CHECK (mild_illness IN (0, 1)),

    CONSTRAINT uq_daily_context UNIQUE (user_id, date_key),

    CONSTRAINT fk_daily_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id),

    CONSTRAINT fk_daily_date
        FOREIGN KEY (date_key)
        REFERENCES dates(date_key)
);


-- ============================================================
-- HOURLY BEHAVIOR TABLE
-- ============================================================

CREATE TABLE hourly_behavior (
    hourly_record_id INT AUTO_INCREMENT PRIMARY KEY,

    user_id BIGINT NOT NULL,
    activity_hour DATETIME NOT NULL,
    date_key INT NOT NULL,
    hour_key INT NOT NULL,

    step_total DOUBLE,
    calories DOUBLE,
    total_intensity DOUBLE,
    average_intensity DOUBLE,

    is_active_hour TINYINT,
    is_sedentary_hour TINYINT,
    is_high_intensity_hour TINYINT,

    calories_per_step DOUBLE,
    hourly_behavior_risk TINYINT,

    rolling_6hr_steps DOUBLE,
    rolling_6hr_calories DOUBLE,
    rolling_6hr_intensity DOUBLE,

    health_score DOUBLE,
    health_risk_level VARCHAR(30),
    health_risk_binary TINYINT,

    CONSTRAINT chk_is_active_hour CHECK (is_active_hour IN (0, 1)),
    CONSTRAINT chk_is_sedentary_hour CHECK (is_sedentary_hour IN (0, 1)),
    CONSTRAINT chk_is_high_intensity_hour CHECK (is_high_intensity_hour IN (0, 1)),
    CONSTRAINT chk_hourly_behavior_risk CHECK (hourly_behavior_risk IN (0, 1)),
    CONSTRAINT chk_health_risk_binary CHECK (health_risk_binary IN (0, 1)),

    CONSTRAINT uq_hourly_behavior UNIQUE (user_id, activity_hour),

    CONSTRAINT fk_hourly_user
        FOREIGN KEY (user_id)
        REFERENCES users(user_id),

    CONSTRAINT fk_hourly_date
        FOREIGN KEY (date_key)
        REFERENCES dates(date_key),

    CONSTRAINT fk_hourly_hour
        FOREIGN KEY (hour_key)
        REFERENCES hours(hour_key)
);


-- ============================================================
-- INDEXES FOR FASTER SQL QUERIES
-- ============================================================

CREATE INDEX idx_hourly_user_date
ON hourly_behavior (user_id, date_key);

CREATE INDEX idx_hourly_activity_hour
ON hourly_behavior (activity_hour);

CREATE INDEX idx_weather_date
ON weather_context (date_key);

CREATE INDEX idx_hourly_health_risk
ON hourly_behavior (health_risk_level, health_risk_binary);

CREATE INDEX idx_daily_user_date
ON daily_health_context (user_id, date_key);