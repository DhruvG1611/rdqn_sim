from reliability import euclidean, link_reliability, same_direction, R_VEHICLE
from fms import fms

def run_rvfm(fl_pos, fl_speed, fl_angle, candidates, k=3):
    """
    RVFM: uses FMS with all 5 metrics.
    Returns indices of selected candidates.
    """
    return fms(fl_pos, fl_speed, fl_angle, candidates, k)


def run_vctg(fl_pos, fl_speed, fl_angle, candidates, k=3):
    """
    Vehicle Connection Time Greedy — selects based on
    connection time between broker and candidate only (mt1 only).
    """
    scores = []
    for c in candidates:
        d  = euclidean(fl_pos, c['pos'])
        sd = same_direction(fl_angle, c['angle'])
        rl = link_reliability(d, fl_speed, c['speed'], sd)
        scores.append(rl)

    ranked = sorted(range(len(candidates)),
                    key=lambda i: scores[i], reverse=True)
    return ranked[:k]


def run_rgb(fl_pos, fl_speed, fl_angle, candidates, k=3,
            rsu_pos=(500, 0)):
    """
    RSU Greedy Based — selects based on connection time
    between candidate and RSU only.
    """
    scores = []
    for c in candidates:
        d = euclidean(c['pos'], rsu_pos)
        # closer to RSU = higher score
        scores.append(1.0 / (d + 1e-6))

    ranked = sorted(range(len(candidates)),
                    key=lambda i: scores[i], reverse=True)
    return ranked[:k]