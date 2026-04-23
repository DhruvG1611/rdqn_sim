import json
import matplotlib.pyplot as plt
import numpy as np

with open("results/results.json") as f:
    results = json.load(f)

ALGORITHMS = ['RVFM-CSM', 'RVFM-GMM', 'VCTG-CSM',
              'VCTG-GMM', 'RGB-CSM',  'RGB-GMM']
COLORS     = ['#2196F3', '#64B5F6', '#4CAF50',
              '#81C784', '#FF5722', '#FF8A65']


def plot_bar(ax, data_key, x_key, metric, ylabel, title):
    data_per_algo = []
    x_labels = None

    for name in ALGORITHMS:
        data     = results[name][data_key]
        x_labels = [str(d[x_key]) for d in data]
        y        = [d[metric] for d in data]
        data_per_algo.append(y)

    n_groups = len(x_labels)
    n_bars   = len(ALGORITHMS)
    width    = 0.12
    x        = np.arange(n_groups)

    for i, (name, y) in enumerate(zip(ALGORITHMS, data_per_algo)):
        offset = (i - n_bars / 2 + 0.5) * width
        ax.bar(x + offset, y, width=width,
               label=name, color=COLORS[i],
               edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_xlabel(x_key.replace('_', ' ').title())
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6)
    ax.grid(True, axis='y', alpha=0.3)


fig, axes = plt.subplots(3, 3, figsize=(16, 11))
fig.suptitle("RVFM vs VCTG vs RGB — Reproduced Results", fontsize=13)

# Row 1: Stability period
plot_bar(axes[0,0], 'by_vehicles', 'n_vehicles',
         'stability', 'Stability period (steps)',
         'Stability vs Vehicles')
plot_bar(axes[0,1], 'by_speed',    'speed',
         'stability', 'Stability period (steps)',
         'Stability vs Speed')
plot_bar(axes[0,2], 'by_datasize', 'data_size',
         'stability', 'Stability period (steps)',
         'Stability vs Data Size')

# Row 2: Delay
plot_bar(axes[1,0], 'by_vehicles', 'n_vehicles',
         'delay', 'Delay (s)',
         'Delay vs Vehicles')
plot_bar(axes[1,1], 'by_speed',    'speed',
         'delay', 'Delay (s)',
         'Delay vs Speed')
plot_bar(axes[1,2], 'by_datasize', 'data_size',
         'delay', 'Delay (s)',
         'Delay vs Data Size')

# Row 3: Throughput
plot_bar(axes[2,0], 'by_vehicles', 'n_vehicles',
         'throughput', 'Throughput (Kbps)',
         'Throughput vs Vehicles')
plot_bar(axes[2,1], 'by_speed',    'speed',
         'throughput', 'Throughput (Kbps)',
         'Throughput vs Speed')
plot_bar(axes[2,2], 'by_datasize', 'data_size',
         'throughput', 'Throughput (Kbps)',
         'Throughput vs Data Size')

plt.tight_layout()
plt.savefig("results/reproduced_results.png", dpi=150)
plt.show()