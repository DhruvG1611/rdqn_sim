import numpy as np

def csm_positions(n_vehicles, n_steps, speed=15.0, road_length=2000, dt=1.0):
    """
    Constant Speed Mobility — every vehicle moves at fixed speed.
    Returns positions array shape (n_steps, n_vehicles, 2)
    """
    # random starting positions along the highway
    x0 = np.random.uniform(0, road_length, n_vehicles)
    y0 = np.random.uniform(0, 200, n_vehicles)   # 200m road width

    positions = np.zeros((n_steps, n_vehicles, 2))
    speeds    = np.full(n_vehicles, speed)
    angles    = np.zeros(n_vehicles)              # all moving same direction

    for t in range(n_steps):
        x0 = (x0 + speeds * np.cos(np.radians(angles)) * dt) % road_length
        y0 = np.clip(y0 + speeds * np.sin(np.radians(angles)) * dt, 0, 200)
        positions[t] = np.stack([x0, y0], axis=1)

    return positions, speeds, angles


def gmm_positions(n_vehicles, n_steps,
                  mean_speed=15.0,
                  road_length=2000,
                  dt=1.0,
                  gamma_u=0.85,
                  gamma_theta=0.85):

    sigma_u = 1.5
    sigma_theta = 0.15
    mean_theta = 0.0

    x = np.random.uniform(0, road_length, n_vehicles)

    lane_centers = np.array([20, 60, 100, 140, 180])
    lane_idx = np.random.randint(0, len(lane_centers), n_vehicles)
    y = lane_centers[lane_idx].astype(float)

    speed = np.full(n_vehicles, mean_speed)
    theta = np.zeros(n_vehicles)

    positions = np.zeros((n_steps, n_vehicles, 2))
    speeds = np.zeros((n_steps, n_vehicles))
    angles = np.zeros((n_steps, n_vehicles))  # degrees (for logging)

    for t in range(n_steps):

        theta = (gamma_theta * theta
                 + (1 - gamma_theta) * mean_theta
                 + np.sqrt(1 - gamma_theta**2) * sigma_theta * np.random.randn(n_vehicles))

        theta = (theta + np.pi) % (2*np.pi) - np.pi

        speed = (gamma_u * speed
                 + (1 - gamma_u) * mean_speed
                 + np.sqrt(1 - gamma_u**2) * sigma_u * np.random.randn(n_vehicles))

        speed = np.clip(speed, 0, 30)

        x = (x + speed * np.cos(theta) * dt) % road_length
        y = np.clip(y + 0.05 * speed * np.sin(theta) * dt, 0, 200)

        positions[t] = np.stack([x, y], axis=1)
        speeds[t] = speed
        angles[t] = np.degrees(theta)

    return positions, speeds, angles