from reliability import link_reliability, euclidean, same_direction, R_VEHICLE

# weights from Table IV of the paper
WEIGHTS = [0.3, 0.3, 0.2, 0.1, 0.1]
RSU_POSITIONS = [(500, 0), (1500, 0)]
R_RSU = 300.0


def rsu_signal(pos):
    best = 0.0
    for rsu in RSU_POSITIONS:
        d = euclidean(pos, rsu)
        if d <= R_RSU:
            best = max(best, 1.0 - d / R_RSU)
    return best


def normalize(values, positive=True):
    mn, mx = min(values), max(values)
    if mx == mn:
        return [1.0] * len(values)
    if positive:
        return [(v - mn) / (mx - mn) for v in values]
    else:
        return [(mx - v) / (mx - mn) for v in values]


def fms(fl_pos, fl_speed, fl_angle, candidates, k=3):
    """
    candidates: list of dicts with pos, speed, angle, resources
    Returns indices of top-k candidates sorted by score.
    """
    if len(candidates) < k:
        return list(range(len(candidates)))

    n = len(candidates)
    mt1, mt2, mt3, mt4, mt5 = [], [], [], [], []

    for c in candidates:
        d  = euclidean(fl_pos, c['pos'])
        sd = same_direction(fl_angle, c['angle'])

        mt1.append(link_reliability(d, fl_speed, c['speed'], sd))
        mt2.append(rsu_signal(c['pos']))
        hops = 1 if d <= R_VEHICLE else 2
        mt3.append(hops / max(n, 1))
        mt4.append(c.get('resources', 1.0))
        diff = abs(fl_angle - c['angle']) % 360
        mt5.append(1.0 - (min(diff, 360-diff) / 180.0))

    L1 = normalize(mt1, positive=True)
    L2 = normalize(mt2, positive=True)
    L3 = normalize(mt3, positive=False)
    L4 = normalize(mt4, positive=True)
    L5 = normalize(mt5, positive=True)

    scores = [
        WEIGHTS[0]*L1[i] + WEIGHTS[1]*L2[i] + WEIGHTS[2]*L3[i] +
        WEIGHTS[3]*L4[i] + WEIGHTS[4]*L5[i]
        for i in range(n)
    ]

    ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
    return ranked[:k]