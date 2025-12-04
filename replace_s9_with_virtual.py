#!/usr/bin/env python3
"""
Replace original sensor s9 in windowed feature arrays with virtual sensor output.
Writes out new arrays: X_train_vs.npy, X_val_vs.npy, X_test_vs.npy
"""
import os
import numpy as np
import argparse

def replace_s9_feature(X_path: str, virt_path: str, out_path: str, idx_s9: int):
    X = np.load(X_path)
    v = np.load(virt_path).reshape(-1)
    N, W, D = X.shape
    if v.shape[0] != N:
        raise ValueError(f"Mismatch: X has {N} samples, virtual has {v.shape[0]}")
    # Broadcast the virtual value across the window dimension
    v_exp = np.tile(v[:, None], (1, W))
    X_new = X.copy()
    X_new[:, :, idx_s9] = v_exp
    np.save(out_path, X_new)
    print(f"✔ Saved replaced array: {out_path} (shape={X_new.shape})")

def main():
    parser = argparse.ArgumentParser(description="Replace s9 sensor with virtual sensor values")
    parser.add_argument("--proc_dir",    type=str, required=True,
                        help="Folder containing X_train.npy, X_val.npy, X_test.npy")
    parser.add_argument("--virt_train",  type=str, required=True,
                        help="Virtual sensor output for train split (.npy)")
    parser.add_argument("--virt_val",    type=str, required=True,
                        help="Virtual sensor output for val split (.npy)")
    parser.add_argument("--virt_test",   type=str, required=True,
                        help="Virtual sensor output for test split (.npy)")
    parser.add_argument("--idx_s9",      type=int, default=8,
                        help="0-based index of s9 in the features")
    args = parser.parse_args()

    pd = args.proc_dir
    idx = args.idx_s9

    replace_s9_feature(os.path.join(pd, "X_train.npy"), args.virt_train,
                       os.path.join(pd, "X_train_vs.npy"), idx)
    replace_s9_feature(os.path.join(pd, "X_val.npy"),   args.virt_val,
                       os.path.join(pd, "X_val_vs.npy"),   idx)
    replace_s9_feature(os.path.join(pd, "X_test.npy"),  args.virt_test,
                       os.path.join(pd, "X_test_vs.npy"),  idx)

if __name__ == "__main__":
    main()
