# SPDX-License-Identifier: GPL-3.0-only
"""Dataset 1 position-aided filter translated from KF-GINS-Matlab.

Based on KF-GINS-Matlab, copyright (C) 2024, i2Nav Group, Wuhan University.
Python translation and innovation downweighting added December 2026.
The run uses the supplied ProcessConfig1 parameters.
"""
from math import atan, atan2, cos, pi, sin, sqrt, tan

import numpy as np

EARTH_RATE = 7.2921151467e-5
EARTH_RADIUS = 6378137.0
ECCENTRICITY_SQ = 0.0066943799901413156
CORRELATION_TIME = 4 * 3600
IDENTITY3 = np.eye(3)
IDENTITY21 = np.eye(21)
ANTENNA_LEVER = np.array([0.136, -0.301, -0.184])
INITIAL_STD = np.r_[
    [0.005, 0.004, 0.008], [0.003, 0.004, 0.004],
    np.deg2rad([0.003, 0.003, 0.023]),
    np.full(3, np.deg2rad(0.027)/3600), np.full(3, 15e-5), np.full(6, 300e-6),
]
PROCESS_STD = np.r_[np.full(3, 0.03/60), np.full(3, np.deg2rad(0.003)/60),
                    INITIAL_STD[9:]*sqrt(2/CORRELATION_TIME)]
Q_CONTINUOUS = np.diag(PROCESS_STD**2)


def cross(a, b):
    return np.array([a[1]*b[2] - a[2]*b[1],
                     a[2]*b[0] - a[0]*b[2],
                     a[0]*b[1] - a[1]*b[0]])


def skew(a):
    x, y, z = a
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def quaternion_product(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    result = np.array([
        aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
        aw*by+ay*bw+az*bx-ax*bz, aw*bz+az*bw+ax*by-ay*bx,
    ])
    norm = sqrt(result @ result)
    return result / (norm if result[0] >= 0 else -norm)


def rotation_quaternion(vector):
    angle = sqrt(vector @ vector)
    factor = 0.5 if angle < 5e-6 else sin(angle/2)/angle
    return np.array([cos(angle/2), *(vector*factor)])


def rotation_vector(quaternion):
    vector = quaternion[1:]
    magnitude = sqrt(vector @ vector)
    if magnitude < 1e-10:
        return np.zeros(3)
    return vector * (2*atan2(magnitude, quaternion[0])/magnitude)


def body_to_ned(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z],
    ])


def attitude_from_matrix(matrix):
    return np.array([atan2(matrix[2, 1], matrix[2, 2]),
                     atan2(-matrix[2, 0], np.hypot(matrix[2, 1], matrix[2, 2])),
                     atan2(matrix[1, 0], matrix[0, 0])])


def ned_to_earth(lat, lon):
    s1, c1 = sin(lon/2), cos(lon/2)
    s2, c2 = sin(-pi/4-lat/2), cos(-pi/4-lat/2)
    return np.array([c1*c2, -s1*s2, c1*s2, c2*s1])


def geodetic_from_quaternion(q, height):
    return np.array([-2*atan(q[2]/q[0])-pi/2, 2*atan2(q[3], q[0]), height])


def earth_radii(lat):
    denominator = 1 - ECCENTRICITY_SQ*sin(lat)**2
    return (EARTH_RADIUS*(1-ECCENTRICITY_SQ)/denominator**1.5,
            EARTH_RADIUS/sqrt(denominator))


def gravity(position):
    s = sin(position[0])**2
    h = position[2]
    return (9.7803267715*(1 + 0.0052790414*s + 0.0000232718*s**2
                          + 0.0000001262*s**3 + 0.0000000007*s**4)
            - (3.0877e-6 - 4.3e-9*s)*h + 0.72e-12*h*h)


def earth_and_transport_rates(position, velocity, rm, rn):
    lat, _, height = position
    vn, ve, _ = velocity
    return (np.array([EARTH_RATE*cos(lat), 0, -EARTH_RATE*sin(lat)]),
            np.array([ve/(rn+height), -vn/(rm+height), -ve*tan(lat)/(rn+height)]))


def mechanize(position, velocity, attitude, previous, current, dt):
    old_angle, old_vel = previous[:3], previous[3:]
    angle, delta_vel = current[:3], current[3:]
    rotation = body_to_ned(attitude)
    rm, rn = earth_radii(position[0])
    earth, transport = earth_and_transport_rates(position, velocity, rm, rn)

    specific_body = (delta_vel + cross(angle, delta_vel)/2
                     + (cross(old_angle, delta_vel) + cross(old_vel, angle))/12)
    specific_ned = rotation @ specific_body
    velocity_step = ((IDENTITY3-skew((earth+transport)*dt/2)) @ specific_ned
                     + (np.array([0, 0, gravity(position)])-cross(2*earth+transport, velocity))*dt)
    mid_velocity = velocity + velocity_step/2
    q_ne = ned_to_earth(*position[:2])
    half_earth = rotation_quaternion(np.array([0, 0, -EARTH_RATE*dt/2]))
    mid_ne = quaternion_product(quaternion_product(half_earth, q_ne),
                                rotation_quaternion((earth+transport)*dt/2))
    mid_position = geodetic_from_quaternion(mid_ne, position[2]-mid_velocity[2]*dt/2)
    rm, rn = earth_radii(mid_position[0])
    earth, transport = earth_and_transport_rates(mid_position, mid_velocity, rm, rn)
    new_velocity = (velocity + (IDENTITY3-skew((earth+transport)*dt/2)) @ specific_ned
                    + (np.array([0, 0, gravity(mid_position)])-cross(2*earth+transport, mid_velocity))*dt)

    mid_velocity = (velocity+new_velocity)/2
    mid_position = position + (mid_velocity*dt/2) / np.array([
        rm+position[2], (rn+position[2])*cos(position[0]), -1,
    ])
    rm, rn = earth_radii(mid_position[0])
    earth, transport = earth_and_transport_rates(mid_position, mid_velocity, rm, rn)
    full_earth = rotation_quaternion(np.array([0, 0, -EARTH_RATE*dt]))
    new_ne = quaternion_product(quaternion_product(full_earth, q_ne),
                                rotation_quaternion((earth+transport)*dt))
    new_position = geodetic_from_quaternion(new_ne, position[2]-mid_velocity[2]*dt)

    inverse_sign = np.array([1, -1, -1, -1])
    new_ne = ned_to_earth(*new_position[:2])
    frame_delta = quaternion_product(quaternion_product(q_ne*inverse_sign, full_earth*inverse_sign), new_ne)
    mid_ne = quaternion_product(quaternion_product(half_earth, q_ne),
                                rotation_quaternion(rotation_vector(frame_delta)/2))
    mid_position = geodetic_from_quaternion(mid_ne, (position[2]+new_position[2])/2)
    rm, rn = earth_radii(mid_position[0])
    earth, transport = earth_and_transport_rates(mid_position, mid_velocity, rm, rn)
    nav_rotation = rotation_quaternion(-(earth+transport)*dt)
    body_rotation = rotation_quaternion(angle+cross(old_angle, angle)/12)
    new_attitude = quaternion_product(quaternion_product(nav_rotation, attitude), body_rotation)
    return new_position, new_velocity, new_attitude


def propagate_covariance(covariance, position, velocity, rotation, increment, dt):
    latitude, _, height = position
    vn, ve, vd = velocity
    rm, rn = earth_radii(latitude)
    rmh, rnh = rm+height, rn+height
    s, c, tangent = sin(latitude), cos(latitude), tan(latitude)
    omega = EARTH_RATE
    body_rate, specific_force = increment[:3]/dt, increment[3:]/dt
    earth, transport = earth_and_transport_rates(position, velocity, rm, rn)

    f = np.zeros((21, 21))
    f[:3, :3] = [[-vd/rmh, 0, vn/rmh],
                 [ve*tangent/rnh, -(vd+vn*tangent)/rnh, ve/rnh],
                 [0, 0, 0]]
    f[:3, 3:6] = IDENTITY3
    f[3:6, :3] = [
        [-2*ve*omega*c/rmh-ve**2/(rmh*rnh*c**2), 0, vn*vd/rmh**2-ve**2*tangent/rnh**2],
        [2*omega*(vn*c-vd*s)/rmh+vn*ve/(rmh*rnh*c**2), 0, (ve*vd+vn*ve*tangent)/rnh**2],
        [2*omega*ve*s/rmh, 0, -ve**2/rnh**2-vn**2/rmh**2+2*gravity(position)/(sqrt(rm*rn)+height)],
    ]
    f[3:6, 3:6] = [
        [vd/rmh, -2*(omega*s+ve*tangent/rnh), vn/rmh],
        [2*omega*s+ve*tangent/rnh, (vd+vn*tangent)/rnh, 2*omega*c+ve/rnh],
        [-2*vn/rmh, -2*(omega*c+ve/rnh), 0],
    ]
    f[3:6, 6:9] = skew(rotation @ specific_force)
    f[3:6, 12:15] = rotation
    f[3:6, 18:21] = rotation * specific_force
    f[6:9, :3] = [[-omega*s/rmh, 0, ve/rnh**2], [0, 0, -vn/rmh**2],
                   [-omega*c/rmh-ve/(rmh*rnh*c**2), 0, ve*tangent/rnh**2]]
    f[6:9, 3:6] = [[0, 1/rnh, 0], [-1/rmh, 0, 0], [0, -tangent/rnh, 0]]
    f[6:9, 6:9] = -skew(earth+transport)
    f[6:9, 9:12] = -rotation
    f[6:9, 15:18] = -rotation * body_rate
    f[9:, 9:] = -IDENTITY21[9:, 9:] / CORRELATION_TIME
    transition = IDENTITY21 + f*dt

    noise_drive = np.zeros((21, 18))
    noise_drive[3:6, :3] = rotation
    noise_drive[6:9, 3:6] = rotation
    noise_drive[9:, 6:] = IDENTITY21[9:, 9:]
    noise = (noise_drive @ Q_CONTINUOUS @ noise_drive.T)*dt
    return transition @ covariance @ transition.T + (transition @ noise @ transition.T + noise)/2


def position_update(position, velocity, attitude, calibration, covariance, fix, threshold):
    if np.any(fix[4:7] > 5):
        return position, velocity, attitude, calibration, covariance, np.nan, np.nan
    rm, rn = earth_radii(position[0])
    mapping = np.array([rm+position[2], (rn+position[2])*cos(position[0]), -1])
    lever_ned = body_to_ned(attitude) @ ANTENNA_LEVER
    innovation = mapping*(position-fix[1:4]) + lever_ned
    h = np.zeros((3, 21))
    h[:, :3] = IDENTITY3
    h[:, 6:9] = skew(lever_ned)
    r = np.diag(fix[4:7]**2)
    ph_t = covariance @ h.T
    projected_covariance = h @ ph_t
    nis = float(innovation @ np.linalg.solve(projected_covariance+r, innovation))
    inflation = max(1.0, nis/threshold)
    r = inflation*r
    gain = np.linalg.solve((projected_covariance+r).T, ph_t.T).T
    correction = gain @ innovation
    joseph = IDENTITY21 - gain @ h
    covariance = joseph @ covariance @ joseph.T + gain @ r @ gain.T
    return (position-correction[:3]/mapping, velocity-correction[3:6],
            quaternion_product(rotation_quaternion(correction[6:9]), attitude),
            calibration+correction[9:], covariance, nis, inflation)


def zero_velocity_update(position, velocity, attitude, calibration, covariance, std=0.03):
    """Fuse zero NED velocity at a detected stop."""
    h = np.zeros((3, 21))
    h[:, 3:6] = IDENTITY3
    r = IDENTITY3 * std**2
    ph_t = covariance @ h.T
    gain = np.linalg.solve((h @ ph_t + r).T, ph_t.T).T
    correction = gain @ velocity
    joseph = IDENTITY21 - gain @ h
    covariance = joseph @ covariance @ joseph.T + gain @ r @ gain.T
    rm, rn = earth_radii(position[0])
    mapping = np.array([rm+position[2], (rn+position[2])*cos(position[0]), -1])
    return (position-correction[:3]/mapping, velocity-correction[3:6],
            quaternion_product(rotation_quaternion(correction[6:9]), attitude),
            calibration+correction[9:], covariance)


def run_filter(imu, fixes, threshold=np.inf, *, outages=(), stationary_ticks=()):
    """Return the navigation and update log. A multiplier of zero marks a ZUPT."""
    start = max(456300, imu[0, 0], fixes[0, 0])
    end = min(imu[-1, 0], fixes[-1, 0])
    imu = imu[(imu[:, 0] >= start) & (imu[:, 0] <= end)]
    fixes = fixes[(fixes[:, 0] >= start) & (fixes[:, 0] <= end)].copy()
    fixes[:, 1:3] = np.deg2rad(fixes[:, 1:3])
    masked = np.zeros(len(fixes), dtype=bool)
    for outage_start, outage_end in outages:
        masked |= (fixes[:, 0] >= outage_start) & (fixes[:, 0] < outage_end)
    stationary_ticks = set(stationary_ticks)
    position = np.r_[np.deg2rad([30.4447873701, 114.4718632047]), 20.899]
    velocity = np.zeros(3)
    roll, pitch, yaw = np.deg2rad([0.854, -2.034, 185.702])
    attitude = quaternion_product(
        quaternion_product(rotation_quaternion(np.array([0, 0, yaw])),
                           rotation_quaternion(np.array([0, pitch, 0]))),
        rotation_quaternion(np.array([roll, 0, 0])),
    )
    calibration = np.zeros(12)
    covariance = np.diag(INITIAL_STD**2)
    previous = imu[0, 1:].copy()
    fix_index = np.searchsorted(fixes[:, 0], imu[0, 0])
    navigation = np.empty((len(imu)-2, 10))
    diagnostics = []
    for row, (last_time, sample) in enumerate(zip(imu[:-2, 0], imu[1:-1])):
        time = sample[0]
        dt = time-last_time
        current = (sample[1:]-dt*calibration[:6])/(1+calibration[6:])
        while fix_index < len(fixes) and fixes[fix_index, 0] < last_time:
            fix_index += 1
        if fix_index == len(fixes):
            return navigation[:row], np.asarray(diagnostics)
        fix = fixes[fix_index]
        # Suppressed fixes leave the IMU propagation step intact.
        if fix[0] < time and masked[fix_index] and fix[0] not in stationary_ticks:
            fix_index += 1
        elif fix[0] < time:
            if fix[0] > last_time:
                first_dt = fix[0]-last_time
                fraction = first_dt/dt
                first = current*fraction
                position, velocity, attitude = mechanize(position, velocity, attitude, previous, first, first_dt)
                covariance = propagate_covariance(covariance, position, velocity, body_to_ned(attitude), first, first_dt)
                previous, current, dt = first, current*(1-fraction), time-fix[0]
            if masked[fix_index]:
                position, velocity, attitude, calibration, covariance = zero_velocity_update(
                    position, velocity, attitude, calibration, covariance
                )
                diagnostics.append((fix[0], np.nan, 0.0))
            else:
                position, velocity, attitude, calibration, covariance, nis, inflation = position_update(
                    position, velocity, attitude, calibration, covariance, fix, threshold
                )
                diagnostics.append((fix[0], nis, inflation))
            fix_index += 1
        position, velocity, attitude = mechanize(position, velocity, attitude, previous, current, dt)
        rotation = body_to_ned(attitude)
        covariance = propagate_covariance(covariance, position, velocity, rotation, current, dt)
        navigation[row] = [time, *np.rad2deg(position[:2]), position[2],
                           *velocity, *np.rad2deg(attitude_from_matrix(rotation))]
        previous = current
    return navigation, np.asarray(diagnostics)
