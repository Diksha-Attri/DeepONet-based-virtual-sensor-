#!/usr/bin/env python3
"""
Inspect and compare true vs virtual sensor s9 data for your healthy dataset.
Usage:
  python check_sensor_s9.py \
    --true_path "D:/virtual sensor/transformer/deeponet_outputs/true_s9_test.npy" \
    --virt_path "D:/virtual sensor/transformer/deeponet_outputs/virtual_sensor_s9.npy" \
    --out_dir  "D:/virtual sensor/transformer/deeponet_outputs/checks/"
"""

import numpy as np
import os
import argparse
import matplotlib.pyplot as plt

def load_array(path):
    arr = np.load(path)
    print(f"Loaded {path}, shape = {arr.shape}")
    return arr

def compute_stats(y_true, y_virt):
    diff = y_true - y_virt
    rmse = np.sqrt(np.mean(diff**2))
    mae  = np.mean(np.abs(diff))
    corr = np.corrcoef(y_true.flatten(), y_virt.flatten())[0,1]
    stats = {
        "RMSE"     : float(rmse),
        "MAE"      : float(mae),
        "Correlation": float(corr),
        "Mean_true": float(np.mean(y_true)),
        "Std_true" : float(np.std(y_true)),
        "Mean_virt": float(np.mean(y_virt)),
        "Std_virt" : float(np.std(y_virt)),
    }
    return stats

def plot_time_series(y_true, y_virt, out_dir, num=300):
    plt.figure(figsize=(10,4))
    plt.plot(y_true[:num], label="True s9", lw=2)
    plt.plot(y_virt[:num], label="Virtual s9", lw=1.5, alpha=0.8)
    plt.legend()
    plt.title("True vs Virtual s9 (first {} samples)".format(num))
    plt.xlabel("Sample")
    plt.ylabel("Value")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(out_dir, "timeseries_true_vs_virtual_s9.png")
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"Saved time-series plot: {fname}")

def plot_histograms(y_true, y_virt, out_dir):
    plt.figure(figsize=(8,6))
    plt.hist(y_true.flatten(), bins=100, alpha=0.6, label="True s9")
    plt.hist(y_virt.flatten(), bins=100, alpha=0.6, label="Virtual s9")
    plt.legend()
    plt.title("Distribution: True vs Virtual s9")
    plt.xlabel("Value")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(out_dir, "hist_true_vs_virtual_s9.png")
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"Saved histogram: {fname}")

def main():
    parser = argparse.ArgumentParser(description="Check true vs virtual s9 sensor data")
    parser.add_argument("--true_path", type=str, required=True, help="Path to true s9 data (.npy)")
    parser.add_argument("--virt_path", type=str, required=True, help="Path to virtual s9 data (.npy)")
    parser.add_argument("--out_dir",   type=str, required=True, help="Directory to save plots/reports")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    y_true = load_array(args.true_path)
    y_virt = load_array(args.virt_path)

    if y_true.shape != y_virt.shape:
        print("WARNING: Shape mismatch! True:", y_true.shape, "Virtual:", y_virt.shape)

    stats = compute_stats(y_true, y_virt)
    print("=== Statistics ===")
    for k,v in stats.items():
        print(f"{k:>12} : {v:.4f}")

    plot_time_series(y_true, y_virt, args.out_dir)
    plot_histograms(y_true, y_virt, args.out_dir)

    # Save stats to file
    import json
    fpath = os.path.join(args.out_dir, "check_stats_s9.json")
    with open(fpath, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats report: {fpath}")

if __name__ == "__main__":
    main()
