#!/usr/bin/env python3
"""Plot all metrics across epochs for dev10 NOCS vs TOYL + baseline/dev5 reference lines."""
import json, os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_ROOT = "exp_data/dev10/results"

# Collect dev10 data
epochs = {}
for dataset in ['nocs', 'toyl']:
    ds_dir = os.path.join(RESULTS_ROOT, dataset)
    if not os.path.isdir(ds_dir):
        continue
    for epoch_dir in sorted(os.listdir(ds_dir)):
        m = re.search(r'epoch(\d{4})', epoch_dir)
        if not m: continue
        ep = int(m.group(1))
        full_dir = os.path.join(ds_dir, epoch_dir)
        for fname in os.listdir(full_dir):
            if not fname.endswith('.json'): continue
            with open(os.path.join(full_dir, fname)) as f:
                data = json.load(f)
            row = {}
            for k in ['AR','ADD(S)-0.1d','VSD','MSSD','MSPD','Mean IoU','R error','T error']:
                if k in data and len(data[k]) > 0:
                    row[k] = np.mean(data[k])
            row['ADD'] = row.pop('ADD(S)-0.1d', 0)
            row['mIoU'] = row.pop('Mean IoU', 0)
            epochs.setdefault(dataset, {})[ep] = row

for ds in epochs:
    epochs[ds] = dict(sorted(epochs[ds].items()))

# Load baseline / dev5 reference values
import numpy as np

def load_json(path):
    with open(path) as f: return json.load(f)

baseline_nocs = load_json('exp_data/baseline/results/nocs_cross_scene_test_all_08052026_1228_564.json')
dev5_nocs = load_json('exp_data/dev5/results/nocs_cross_scene_test_all_12052026_0759_57.json')
dev5_toyl = load_json('exp_data/dev5/results/toyl_cross_scene_test_all_12052026_1001_159.json')

def avg(d, key): return np.mean(d[key]) if key in d else 0

refs = {
    ('nocs', 'baseline'): {k: avg(baseline_nocs, k) for k in ['AR','ADD(S)-0.1d','VSD','MSSD','MSPD','Mean IoU','R error','T error']},
    ('nocs', 'dev5'):     {k: avg(dev5_nocs, k) for k in ['AR','ADD(S)-0.1d','VSD','MSSD','MSPD','Mean IoU','R error','T error']},
    ('toyl', 'dev5'):     {k: avg(dev5_toyl, k) for k in ['AR','ADD(S)-0.1d','VSD','MSSD','MSPD','Mean IoU','R error','T error']},
}
# Rename keys
for d in refs.values():
    d['ADD'] = d.pop('ADD(S)-0.1d', 0)
    d['mIoU'] = d.pop('Mean IoU', 0)

# Metrics to plot
metrics = ['AR', 'ADD', 'VSD', 'MSSD', 'MSPD', 'mIoU', 'R error', 'T error']
ylabels = ['AR (↑)', 'ADD-0.1d (↑)', 'VSD (↑)', 'MSSD (↑)', 'MSPD (↑)',
           'mIoU (↑)', 'R error (°) (↓)', 'T error (cm) (↓)']
colors = {'nocs': '#2196F3', 'toyl': '#FF9800'}
ref_styles = {'baseline': ('--', '#2196F3', 0.5), 'dev5': ('-.', 'gray', 0.6)}

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle('dev10: SigLIP2-base Text + RADIOv4 + CATSeg — Per-Epoch Test Results',
             fontsize=16, fontweight='bold')

for idx, (metric, ylabel) in enumerate(zip(metrics, ylabels)):
    ax = axes[idx // 4][idx % 4]

    # Reference lines
    for (ds_name, ref_name), ref_data in refs.items():
        if metric in ref_data:
            ls, c, alpha = ref_styles[ref_name]
            ax.axhline(ref_data[metric], linestyle=ls, color=c, alpha=alpha,
                       linewidth=1.5, label=f'{ds_name} {ref_name}')

    # dev10 curves
    for ds_name, ds_data in epochs.items():
        xs = list(ds_data.keys())
        ys = [ds_data[e][metric] for e in xs]
        ax.plot(xs, ys, 'o-', color=colors[ds_name], linewidth=2, markersize=5,
                label=f'{ds_name.upper()} dev10')
        # mark best epoch
        if metric in ['R error', 'T error']:
            best_ep = min(ds_data, key=lambda e: ds_data[e][metric])
        else:
            best_ep = max(ds_data, key=lambda e: ds_data[e][metric])
        ax.annotate(f'ep{best_ep}', (best_ep, ds_data[best_ep][metric]),
                    color=colors[ds_name], fontsize=8, fontweight='bold',
                    xytext=(0, -14), textcoords='offset points', ha='center')

    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('exp_data/dev10/dev10_metrics.png', dpi=150)
print('Saved to exp_data/dev10/dev10_metrics.png')

print("\n=== SUMMARY ===")
print(f"{'Dataset':8s} {'Method':12s} {'AR':>8s} {'ADD':>8s} {'VSD':>8s} {'mIoU':>8s} {'R err':>8s} {'T err':>8s}")
print("-" * 80)
for label, d in [('NOCS bl', refs[('nocs','baseline')]),
                  ('NOCS d5', refs[('nocs','dev5')]),
                  ('NOCS d10', epochs['nocs'][7]),
                  ('TOYL d5', refs[('toyl','dev5')]),
                  ('TOYL d10', epochs['toyl'][4])]:
    print(f"{label:8s} {'':12s} {d['AR']:8.4f} {d['ADD']:8.4f} {d['VSD']:8.4f} {d['mIoU']:8.4f} {d['R error']:8.1f} {d['T error']:8.1f}")
