"""Schedule GNSS outages and detect stationary epochs from raw IMU data."""

import numpy as np

WARMUP_SECONDS = 180
OUTAGE_SPACING_SECONDS = 180
OUTAGE_DURATION_SECONDS = 60
STOP_WINDOW_SECONDS = 2
STOP_BLOCKS = 10
GYRO_LIMIT_DEG_S = 0.30
ACCEL_EXCURSION_LIMIT_M_S2 = 0.13
GRAVITY_TOLERANCE_M_S2 = 0.08

def outage_windows(imu, fixes):
    first = max(456300, np.ceil(imu[0, 0]), np.ceil(fixes[0, 0]))+WARMUP_SECONDS
    last = min(imu[-1, 0], fixes[-1, 0])
    starts = np.arange(first, last-OUTAGE_DURATION_SECONDS, OUTAGE_SPACING_SECONDS)
    return np.column_stack([starts, starts+OUTAGE_DURATION_SECONDS])


def detect_stationary(imu, ticks):
    """Use trailing raw IMU data. Ground truth and GNSS positions are excluded."""
    time = imu[1:, 0]
    rates = imu[1:, 1:]/np.diff(imu[:, 0])[:, None]
    starts = np.searchsorted(time, ticks-STOP_WINDOW_SECONDS)
    stops = np.searchsorted(time, ticks)
    detected = []
    for tick, start, stop in zip(ticks, starts, stops):
        if stop-start < 2*STOP_BLOCKS or time[stop-1]-time[start] < 1.9:
            continue
        means = np.array([block.mean(axis=0) for block in np.array_split(rates[start:stop], STOP_BLOCKS)])
        max_gyro = np.rad2deg(np.max(np.linalg.norm(means[:, :3], axis=1)))
        mean_acceleration = means[:, 3:].mean(axis=0)
        max_accel_excursion = np.max(np.linalg.norm(means[:, 3:]-mean_acceleration, axis=1))
        gravity_error = abs(np.linalg.norm(mean_acceleration)-9.79)
        if (max_gyro < GYRO_LIMIT_DEG_S and max_accel_excursion < ACCEL_EXCURSION_LIMIT_M_S2
                and gravity_error < GRAVITY_TOLERANCE_M_S2):
            detected.append(tick)
    return np.asarray(detected)


