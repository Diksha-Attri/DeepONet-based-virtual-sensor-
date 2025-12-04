#!/usr/bin/env python3
"""
Generate publication-quality figure comparing RUL predictions: Healthy vs Faulty vs Virtual Sensor
"""
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def load_preds(path):
    d = np.load(path)
    return d["y_true"], d["y_pred"]

def make_error_hist(ax, errors, label, color):
    ax.hist(errors, bins=50, alpha=0.6, color=color, label=label)
    ax.set_xlabel("Prediction Error (y_pred – y_true)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.3)

def main():
    parser = argparse.ArgumentParser(description="RUL prediction comparison plot")
    parser.add_argument("--healthy_preds", type=str, required=True)
    parser.add_argument("--faulty_preds",  type=str, required=True)
    parser.add_argument("--virtual_preds", type=str, required=True)
    parser.add_argument("--output",       type=str, default="RUL_comparison_plot.jpg")
    args = parser.parse_args()

    y_true_h, y_pred_h = load_preds(args.healthy_preds)
    y_true_f, y_pred_f = load_preds(args.faulty_preds)
    y_true_v, y_pred_v = load_preds(args.virtual_preds)

    # assume y_true are same across sets
    y_true = y_true_h

    # errors
    err_h = y_pred_h - y_true
    err_f = y_pred_f - y_true
    err_v = y_pred_v - y_true

    # figure layout
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1,1,0.8], height_ratios=[1,0.4], hspace=0.4, wspace=0.3)

    ax0 = fig.add_subplot(gs[0, :2])
    ax0.scatter(y_true, y_pred_h, label="Healthy",    marker='o', color='tab:blue',    alpha=0.7)
    ax0.scatter(y_true, y_pred_f, label="Faulty",     marker='x', color='tab:orange',  alpha=0.7)
    ax0.scatter(y_true, y_pred_v, label="Virtual-sensor", marker='s', color='tab:green', alpha=0.7)
    lims = [min(y_true.min(), y_pred_h.min(), y_pred_f.min(), y_pred_v.min()),
            max(y_true.max(), y_pred_h.max(), y_pred_f.max(), y_pred_v.max())]
    ax0.plot(lims, lims, 'k--', lw=1, label='Ideal (y_true = y_pred)')
    ax0.set_xlabel("True RUL (cycles)")
    ax0.set_ylabel("Predicted RUL (cycles)")
    ax0.set_title("RUL Prediction Comparison: Healthy vs Faulty vs Virtual Sensor")
    ax0.legend()
    ax0.grid(alpha=0.3)

    # error histograms
    ax1 = fig.add_subplot(gs[1,0])
    make_error_hist(ax1, err_h, "Healthy error",    'tab:blue')

    ax2 = fig.add_subplot(gs[1,1])
    make_error_hist(ax2, err_f, "Faulty error",     'tab:orange')

    ax3 = fig.add_subplot(gs[1,2])
    make_error_hist(ax3, err_v, "Virtual-sensor error", 'tab:green')

    # summary table of metrics
    # compute RMSE & MAE
    def rmse(a,b): return np.sqrt(np.mean((a-b)**2))
    def mae(a,b):  return np.mean(np.abs(a-b))
    metrics = {
      'Healthy':    (rmse(y_true, y_pred_h),    mae(y_true, y_pred_h)),
      'Faulty':     (rmse(y_true, y_pred_f),    mae(y_true, y_pred_f)),
      'Virtual':    (rmse(y_true, y_pred_v),    mae(y_true, y_pred_v)),
    }

    textstr = "Metrics (RMSE / MAE)\n"
    for k,v in metrics.items():
        textstr += f"{k}: {v[0]:.2f} / {v[1]:.2f}\n"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax0.text(0.02, 0.95, textstr, transform=ax0.transAxes, fontsize=10,
             verticalalignment='top', bbox=props)

    # save
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.savefig(args.output, dpi=300)
    print(f"✔ Figure saved to {args.output}")
    plt.show()

if __name__ == "__main__":
    main()
