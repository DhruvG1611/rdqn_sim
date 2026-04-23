import math
import numpy as np
from scipy.special import erf

R_VEHICLE = 250.0   # communication range (m)

def link_reliability(d_ij, u_i, u_j, same_direction,
                     R=R_VEHICLE, delta_t=10.0):
    """
    Equation 18 from the paper.
    Returns probability that link stays alive for delta_t seconds.
    """
    if same_direction:
        u_rel = abs(u_i - u_j)
        if u_rel < 0.01:
            return 1.0
        if d_ij >= R:
            return 0.0
        delta_t_link = (R - d_ij) / u_rel
    else:
        u_sum = u_i + u_j
        if u_sum < 0.01:
            return 0.0
        try:
            delta_t_link = (math.sqrt(R**2) + math.sqrt(max(d_ij**2, 0))) / u_sum
        except ValueError:
            return 0.0

    if delta_t_link <= 0:
        return 0.0

    mu_u  = u_rel if same_direction else (u_i + u_j)
    sig_u = max(mu_u * 0.2, 0.1)

    def z(t):
        return (R / t - mu_u) / (math.sqrt(2) * sig_u) if t > 0 else float('inf')

    try:
        r = erf(z(delta_t)) - erf(z(delta_t + delta_t_link))
        return float(np.clip(r, 0.0, 1.0))
    except Exception:
        return 0.0


def euclidean(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)


def same_direction(angle1, angle2, threshold=90):
    diff = abs(angle1 - angle2) % 360
    if diff > 180:
        diff = 360 - diff
    return diff < threshold