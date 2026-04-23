import numpy as np
import json
import os
from mobility import csm_positions, gmm_positions
from reliability import euclidean, R_VEHICLE
from algorithms import run_rvfm, run_vctg, run_rgb

# ── Paper parameters (Table IV) ───────────────────────────
N_STEPS      = 300
DATA_RATE    = 2.0        # Mbps
FOG_SIZE     = 3          # k members
DT           = 1.0        # timestep in seconds
N_RUNS       = 10         # average over more runs for stability
np.random.seed(42)        # reproducibility


def track_stability_period(positions, speeds, angles,
                           fl_idx, selected_idx, start_t):
    """
    From the moment the fog is formed, count how many consecutive
    seconds ALL members stay within R_VEHICLE of the FL.
    This is the stability period the paper measures.
    """
    period = 0
    for t in range(start_t, N_STEPS):
        fl_pos = tuple(positions[t, fl_idx])
        all_connected = all(
            euclidean(fl_pos, tuple(positions[t, i])) <= R_VEHICLE
            for i in selected_idx
        )
        if all_connected:
            period += DT
        else:
            break
    return period


def compute_delay(data_size_mb, fog_size, stability_period,
                  data_size_for_hops):
    """
    Delay = time to process data across fog members.
    If fog breaks before completion, add reformation overhead.

    Based on paper: delay decreases with more vehicles (more fog
    members = parallel processing), increases with speed and data size.
    """
    if fog_size <= 0:
        return float('inf')

    # base processing time
    processing_time = (data_size_mb * 8) / (fog_size * DATA_RATE)

    # if fog breaks before task completes, add reformation penalty
    if stability_period < processing_time:
        reformation_overhead = processing_time * 0.4  # 40% overhead to reform
        processing_time += reformation_overhead

    # hop delay based on data size (larger data = more hops needed)
    hop_delay = data_size_for_hops * 0.05

    return processing_time + hop_delay


def compute_throughput(data_size_mb, delay_seconds):
    """
    Throughput in Kbps = data processed / time taken.
    Paper shows range of roughly 7-14 Kbps.
    """
    if delay_seconds <= 0:
        return 0.0
    return (data_size_mb * 8 * 1024) / delay_seconds  # convert MB to Kb


def run_scenario(n_vehicles, max_speed, data_size_mb,
                 mobility_model, algorithm_fn, n_runs=N_RUNS):
    """
    Run multiple trials, track proper stability period,
    delay, and throughput. Average across runs.
    """
    stability_periods = []
    delays            = []
    throughputs       = []

    for run in range(n_runs):
        np.random.seed(run * 7 + n_vehicles)  # different but reproducible seed
        resources = np.random.uniform(0.5, 1.0, size=(n_vehicles,))
        if mobility_model == 'csm':
            positions, speeds, angles = csm_positions(
                n_vehicles, N_STEPS, speed=max_speed)
            # CSM: constant speed/angle across all steps
            speeds = np.tile(speeds, (N_STEPS, 1))
            angles = np.tile(angles, (N_STEPS, 1))
        else:
            positions, speeds, angles = gmm_positions(
                n_vehicles, N_STEPS, mean_speed=max_speed)

        fl_idx = np.random.randint(0, n_vehicles)
        run_stability = []
        run_delay     = []
        run_tp        = []

        # sample fog formations every 20 steps to get independent snapshots
        for t in range(10, N_STEPS - 20, 20):
            fl_pos = tuple(positions[t, fl_idx])
            fl_spd = float(speeds[t, fl_idx])
            fl_ang = float(angles[t, fl_idx])

            # find candidates within range
            candidates  = []
            cand_actual = []   # actual vehicle indices
            for i in range(n_vehicles):
                if i == fl_idx:
                    continue
                pos = tuple(positions[t, i])
                if euclidean(fl_pos, pos) <= R_VEHICLE:
                    candidates.append({
                        'pos'      : pos,
                        'speed'    : float(speeds[t, i]),
                        'angle'    : float(angles[t, i]),
                        'resources': float(resources[i]),
                    })
                    cand_actual.append(i)

            if len(candidates) < FOG_SIZE:
                continue

            # run algorithm to select fog members
            selected_local = algorithm_fn(fl_pos, fl_spd, fl_ang, candidates)
            selected_idx   = [cand_actual[s] for s in selected_local]

            # measure how long the fog actually stays connected
            stab = track_stability_period(
                positions, speeds, angles, fl_idx, selected_idx, t)

            delay = compute_delay(data_size_mb, FOG_SIZE,
                                  stab, data_size_mb)
            tp    = compute_throughput(data_size_mb, delay)

            run_stability.append(stab)
            run_delay.append(delay)
            run_tp.append(tp)

        if run_stability:
            stability_periods.append(np.mean(run_stability))
            delays.append(np.mean(run_delay))
            throughputs.append(np.mean(run_tp))

    return (round(np.mean(stability_periods), 3),
            round(np.mean(delays), 3),
            round(np.mean(throughputs), 3))


def run_all():
    algorithms = {
        'RVFM-CSM': (run_rvfm, 'csm'),
        'RVFM-GMM': (run_rvfm, 'gmm'),
        'VCTG-CSM': (run_vctg, 'csm'),
        'VCTG-GMM': (run_vctg, 'gmm'),
        'RGB-CSM' : (run_rgb,  'csm'),
        'RGB-GMM' : (run_rgb,  'gmm'),
    }

    results = {name: {
        'by_vehicles' : [],
        'by_speed'    : [],
        'by_datasize' : [],
    } for name in algorithms}

    # ── Vary number of vehicles (100 to 500) ──────────────
    print("Varying number of vehicles...")
    for n_v in [100, 200, 300, 400, 500]:
        for name, (fn, model) in algorithms.items():
            stab, delay, tp = run_scenario(
                n_vehicles=n_v, max_speed=15,
                data_size_mb=20, mobility_model=model,
                algorithm_fn=fn)
            results[name]['by_vehicles'].append({
                'n_vehicles': n_v,
                'stability' : stab,
                'delay'     : delay,
                'throughput': tp,
            })
        print(f"  n_vehicles={n_v} done")

    # ── Vary speed (5 to 30 m/s) ──────────────────────────
    print("Varying speed...")
    for spd in [5, 10, 15, 20, 25, 30]:
        for name, (fn, model) in algorithms.items():
            stab, delay, tp = run_scenario(
                n_vehicles=200, max_speed=spd,
                data_size_mb=20, mobility_model=model,
                algorithm_fn=fn)
            results[name]['by_speed'].append({
                'speed'     : spd,
                'stability' : stab,
                'delay'     : delay,
                'throughput': tp,
            })
        print(f"  speed={spd} done")

    # ── Vary data size (10 to 40 MB) ──────────────────────
    print("Varying data size...")
    for ds in [10, 15, 20, 25, 30, 35, 40]:
        for name, (fn, model) in algorithms.items():
            stab, delay, tp = run_scenario(
                n_vehicles=200, max_speed=15,
                data_size_mb=ds, mobility_model=model,
                algorithm_fn=fn)
            results[name]['by_datasize'].append({
                'data_size' : ds,
                'stability' : stab,
                'delay'     : delay,
                'throughput': tp,
            })
        print(f"  data_size={ds} done")

    os.makedirs("results", exist_ok=True)
    with open("results/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to results/results.json")
    return results


if __name__ == "__main__":
    run_all()