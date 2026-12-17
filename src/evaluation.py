"""Load Dataset 1 and score matched navigation replays."""

import csv

import numpy as np

from .dataset1_filter import EARTH_RADIUS, ECCENTRICITY_SQ

REFERENCE_STOP_SPEED_M_S = 0.05


def load_dataset(folder):
    paths = [folder / filename for filename in ("Leador-A15.txt", "GNSS-RTK.txt", "truth.nav")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Set dataset_dir in the notebook to the original Dataset 1 folder. Missing: "
            + ", ".join(missing)
        )
    imu, fixes, truth = (np.loadtxt(path, ndmin=2) for path in paths)
    if imu.shape[1] != 7 or fixes.shape[1] != 7 or truth.shape[1] != 11:
        raise ValueError("Expected the original Dataset 1 IMU, GNSS and truth file formats.")
    for data, time_column in ((imu, 0), (fixes, 0), (truth, 1)):
        if len(data) < 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, time_column]) <= 0):
            raise ValueError("Dataset 1 inputs must have finite values and strictly increasing GPS times.")
    return imu, fixes, truth[:, 1:]


def reference_errors(navigation, truth):
    time = navigation[:, 0]
    if time[0] < truth[0, 0] or time[-1] > truth[-1, 0]:
        raise ValueError("The reference must cover all scored navigation epochs.")
    reference = np.column_stack([np.interp(time, truth[:, 0], values) for values in truth[:, 1:4].T])
    latitude = np.deg2rad(reference[:, 0])
    height = reference[:, 2]
    denominator = 1-ECCENTRICITY_SQ*np.sin(latitude)**2
    meridian = EARTH_RADIUS*(1-ECCENTRICITY_SQ)/denominator**1.5
    prime_vertical = EARTH_RADIUS/np.sqrt(denominator)
    scale = np.column_stack([
        (meridian+height)*np.pi/180,
        (prime_vertical+height)*np.cos(latitude)*np.pi/180,
        -np.ones_like(height),
    ])
    return (navigation[:, 1:4]-reference)*scale


def position_metrics(errors):
    return {
        'horizontal_rmse_m': np.sqrt(np.mean(np.sum(errors[:, :2]**2, axis=1))),
        'vertical_rmse_m': np.sqrt(np.mean(errors[:, 2]**2)),
        '3d_rmse_m': np.sqrt(np.mean(np.sum(errors**2, axis=1))),
        'peak_absolute_vertical_error_m': np.max(np.abs(errors[:, 2])),
    }


def compare_matlab(navigation, path):
    matlab = np.loadtxt(path)[:, 1:]
    if matlab.shape != navigation.shape or not np.allclose(
        matlab[:, 0], navigation[:, 0], atol=1e-6, rtol=0
    ):
        raise ValueError("The MATLAB file and Python run have different navigation epochs.")
    difference = navigation[:, 1:] - matlab[:, 1:]
    difference[:, 6:] = (difference[:, 6:]+180) % 360-180
    maximum = np.max(np.abs(difference), axis=0)
    # Check agreement within one unit of the least-significant printed digit.
    tolerance = np.r_[np.full(2, 1e-8), np.full(7, 1e-4)]
    print("Maximum Python versus MATLAB difference (lat, lon, height, NED velocity, RPY):")
    print(np.array2string(maximum, precision=9))
    if np.any(maximum > tolerance):
        raise ValueError("The nominal Python replay differs from the MATLAB export by more than one printed-digit unit.")


def score_innovation(truth, baseline, downweighted, output_dir, event_time, event_half_width):
    output_dir.mkdir(parents=True, exist_ok=True)
    nominal_nav, nominal_log = baseline
    robust_nav, robust_log = downweighted
    time = nominal_nav[:, 0]
    np.testing.assert_array_equal(time, robust_nav[:, 0])
    np.testing.assert_array_equal(nominal_log[:, 0], robust_log[:, 0])
    event = np.abs(time-event_time) <= event_half_width
    if not np.any(event) or np.all(event):
        raise ValueError("The data must cover epochs both inside and outside the event window.")

    rows = []
    errors = {}
    for name, (solution, updates) in (('baseline', baseline), ('downweighted', downweighted)):
        residuals = reference_errors(solution, truth)
        errors[name] = residuals
        for window, mask in (('full_drive', np.ones(len(time), dtype=bool)),
                             (f'event_{2*event_half_width:g}s', event), ('outside_event', ~event)):
            rows.append({'method': name, 'window': window, 'epochs': int(mask.sum()),
                         **position_metrics(residuals[mask])})
        np.savetxt(output_dir / f'{name}_innovations.csv', updates, delimiter=',',
                   header='gps_time_s,nis,covariance_multiplier', comments='', fmt='%.9g')
    with (output_dir / 'position_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    used = np.isfinite(robust_log[:, 2])
    inflated = robust_log[:, 2] > 1
    print(f"Downweighted {np.count_nonzero(inflated)} of {np.count_nonzero(used)} accepted fixes.")
    print(f"Peak covariance multiplier: {np.nanmax(robust_log[:, 2]):.2f}")
    print(f"{'Method':<14} {'Window':<15} {'Horiz. RMSE [cm]':>17} "
          f"{'Vert. RMSE [cm]':>16} {'3D RMSE [cm]':>14} {'Peak vert. [cm]':>16}")
    for row in rows:
        print(f"{row['method']:<14} {row['window']:<15} "
              f"{100*row['horizontal_rmse_m']:17.3f} {100*row['vertical_rmse_m']:16.3f} "
              f"{100*row['3d_rmse_m']:14.3f} {100*row['peak_absolute_vertical_error_m']:16.3f}")
    return time, errors, rows


def score_outages(truth, outage_baseline, outage_zupt, windows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    nav, log = outage_baseline
    aided_nav, aided_log = outage_zupt
    time = nav[:, 0]
    np.testing.assert_array_equal(time, aided_nav[:, 0])
    errors = reference_errors(nav, truth)
    aided_errors = reference_errors(aided_nav, truth)
    aided_ticks = aided_log[aided_log[:, 2] == 0, 0]
    gnss_ticks = aided_log[aided_log[:, 2] != 0, 0]
    np.testing.assert_array_equal(log[:, 0], gnss_ticks)
    for start, end in windows:
        if np.any((gnss_ticks >= start) & (gnss_ticks < end)):
            raise ValueError("A GNSS position was used during a simulated outage.")
    if len(aided_ticks):
        np.testing.assert_array_equal(nav[time < aided_ticks[0]], aided_nav[time < aided_ticks[0]])
    reference_speed = np.linalg.norm(np.column_stack([
        np.interp(aided_ticks, truth[:, 0], component) for component in truth[:, 4:7].T
    ]), axis=1)
    print(f"ZUPTs: {len(aided_ticks)}. Below reference stop speed: "
          f"{np.count_nonzero(reference_speed < REFERENCE_STOP_SPEED_M_S)}.")
    rows = []
    for start, end in windows:
        selected = (time >= start) & (time < end)
        updates = aided_ticks[(aided_ticks >= start) & (aided_ticks < end)]
        row = {'outage_start_gps_s': start, 'outage_end_gps_s': end, 'zupts': len(updates)}
        for label, series in (('baseline', errors), ('zupt', aided_errors)):
            norm = np.linalg.norm(series[selected], axis=1)
            row[f'{label}_peak_3d_m'] = norm.max()
            row[f'{label}_end_3d_m'] = norm[-1]
        rows.append(row)
    with (output_dir / 'outage_window_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(output_dir / 'zero_velocity_updates.csv', np.c_[aided_ticks, reference_speed],
               delimiter=',', header='gps_time_s,reference_speed_m_s', comments='', fmt='%.9g')

    print(f"{'Outage group':<20} {'Peak INS [m]':>13} {'Peak ZUPT [m]':>14} "
          f"{'End INS [m]':>13} {'End ZUPT [m]':>14}")
    groups = (('All', rows), ('With ZUPTs', [row for row in rows if row['zupts']]))
    for label, selected_rows in groups:
        if selected_rows:
            columns = ('baseline_peak_3d_m', 'zupt_peak_3d_m', 'baseline_end_3d_m', 'zupt_end_3d_m')
            values = np.array([[row[name] for name in columns] for row in selected_rows])
            rms = np.sqrt(np.mean(values**2, axis=0))
            group = f"{label} ({len(selected_rows)})"
            print(f"{group:<20} {rms[0]:13.3f} {rms[1]:14.3f} {rms[2]:13.3f} {rms[3]:14.3f}")
    return rows
