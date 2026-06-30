#!/usr/bin/env python3
"""Parse all dev10 evaluation results grouped by dataset and epoch."""
import json, os, re

RESULTS_ROOT = "exp_data/dev10/results"

print(f"{'Epoch':>6s} {'Dataset':8s} {'AR':>8s} {'ADD':>8s} {'VSD':>8s} {'MSSD':>8s} {'MSPD':>8s} {'mIoU':>8s}")
print("-" * 90)

results = []
for dataset in ['nocs', 'toyl']:
    ds_dir = os.path.join(RESULTS_ROOT, dataset)
    if not os.path.isdir(ds_dir):
        continue
    for epoch_dir in sorted(os.listdir(ds_dir)):
        m = re.search(r'epoch(\d{4})', epoch_dir)
        if not m:
            continue
        epoch = int(m.group(1))
        full_dir = os.path.join(ds_dir, epoch_dir)
        for fname in os.listdir(full_dir):
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(full_dir, fname)) as f:
                data = json.load(f)
            ar   = sum(data.get('AR', [0])) / max(len(data.get('AR', [1])), 1)
            add  = sum(data.get('ADD(S)-0.1d', [0])) / max(len(data.get('ADD(S)-0.1d', [1])), 1)
            vsd  = sum(data.get('VSD', [0])) / max(len(data.get('VSD', [1])), 1)
            mssd = sum(data.get('MSSD', [0])) / max(len(data.get('MSSD', [1])), 1)
            mspd = sum(data.get('MSPD', [0])) / max(len(data.get('MSPD', [1])), 1)
            miou = sum(data.get('Mean IoU', [0])) / max(len(data.get('Mean IoU', [1])), 1)
            results.append((epoch, dataset, ar, add, vsd, mssd, mspd, miou))
            print(f"{epoch:6d} {dataset:8s} {ar:8.4f} {add:8.4f} {vsd:8.4f} {mssd:8.4f} {mspd:8.4f} {miou:8.4f}")

for ds in ['nocs', 'toyl']:
    ds_results = [(e, a) for e, d, a, *_ in results if d == ds]
    if ds_results:
        best = max(ds_results, key=lambda x: x[1])
        print(f"\nBest {ds.upper()}: epoch {best[0]}, AR={best[1]:.4f}")
