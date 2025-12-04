#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

KEEP_SENSORS = ["s2","s3","s4","s7","s8","s9","s11","s12","s13","s14","s15","s17","s20","s21"]
SETTINGS = ["setting1","setting2","setting3"]
IDS = ["unit","cycle"]

def read_table(p: Path) -> pd.DataFrame:
    if p.suffix.lower()==".csv":
        return pd.read_csv(p)
    return pd.read_csv(p, sep=r"\s+", header=None, names=["RUL"], engine="python")

def label_train(df, cap=125):
    df = df.copy()
    df["max_cycle"] = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    if cap and cap>0:
        df["RUL"] = np.minimum(df["RUL"], cap)
    return df.drop(columns=["max_cycle"])

def attach_test_rul(test, rul_vec, cap=125):
    engine_order = test.groupby("unit")["cycle"].max().sort_index().index.tolist()
    if len(engine_order)!=len(rul_vec):
        raise ValueError(f"Test units ({len(engine_order)}) != RUL rows ({len(rul_vec)})")
    rul_map = {u: rul_vec.iloc[i] for i,u in enumerate(engine_order)}
    last = test.groupby("unit")["cycle"].max().rename("last_cycle")
    out = test.merge(last, on="unit", how="left")
    out["RUL_true"] = np.where(out["cycle"]==out["last_cycle"], out["unit"].map(rul_map), np.nan)
    if cap and cap>0:
        out["RUL_true"] = np.where(out["RUL_true"].notna(), np.minimum(out["RUL_true"], cap), np.nan)
    return out.drop(columns=["last_cycle"])

def split_by_unit(train_df: pd.DataFrame, val_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    units = train_df["unit"].unique()
    rng.shuffle(units)
    cut = int(len(units)*(1.0-val_ratio))
    tr_units = set(units[:cut])
    tr = train_df[train_df["unit"].isin(tr_units)].copy()
    va = train_df[~train_df["unit"].isin(tr_units)].copy()
    return tr, va

def window_sequences(df, feature_cols, target_col, window=30, stride=1):
    X, y = [], []
    for u, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        vals = g[feature_cols].values
        tgt  = g[target_col].values
        T = len(g)
        for start in range(0, max(0, T-window+1), stride):
            end = start + window
            tval = tgt[end-1]
            if np.isnan(tval):  # for test, only last row has RUL_true
                continue
            X.append(vals[start:end, :])
            y.append(tval)
    if not X:
        return np.empty((0,window,len(feature_cols))), np.empty((0,))
    return np.stack(X), np.array(y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--cap-rul", type=int, default=125)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = Path(args.data_dir); out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    tr_p = data/"train_FD001.csv"; te_p = data/"test_FD001.csv"
    rcsv = data/"RUL_FD001.csv"; rtxt = data/"RUL_FD001.txt"
    assert tr_p.exists() and te_p.exists(), "Missing FD001 CSVs"

    train = read_table(tr_p)
    test  = read_table(te_p)
    train = label_train(train, cap=args.cap_rul)
    rul_series = read_table(rcsv)["RUL"] if rcsv.exists() else read_table(rtxt)["RUL"]
    test = attach_test_rul(test, rul_series, cap=args.cap_rul)

    # Select only settings + 14 sensors
    cols_base = IDS + SETTINGS + KEEP_SENSORS
    assert set(cols_base).issubset(set(train.columns)), "Some required columns missing in train"
    assert set(cols_base).issubset(set(test.columns)),  "Some required columns missing in test"

    train = train[cols_base + ["RUL"]]
    test  = test[cols_base + ["RUL_true"]]

    # Fit scaler on TRAIN only (settings + sensors)
    feat_cols = SETTINGS + KEEP_SENSORS
    scaler = StandardScaler()
    scaler.fit(train[feat_cols])
    train[feat_cols] = scaler.transform(train[feat_cols])
    test[feat_cols]  = scaler.transform(test[feat_cols])

    # Split train/val by unit
    tr_df, va_df = split_by_unit(train, val_ratio=args.val_split, seed=args.seed)

    # Window
    X_train, y_train = window_sequences(tr_df, feat_cols, "RUL", window=args.window, stride=args.stride)
    X_val,   y_val   = window_sequences(va_df,  feat_cols, "RUL", window=args.window, stride=args.stride)
    X_test,  y_test  = window_sequences(test,   feat_cols, "RUL_true", window=args.window, stride=args.stride)

    # Save arrays + meta
    np.save(out/"X_train.npy", X_train); np.save(out/"y_train.npy", y_train)
    np.save(out/"X_val.npy",   X_val);   np.save(out/"y_val.npy",   y_val)
    np.save(out/"X_test.npy",  X_test);  np.save(out/"y_test.npy",  y_test)

    meta = {
        "fold": "FD001",
        "settings": SETTINGS,
        "sensors_kept": KEEP_SENSORS,
        "feature_cols": feat_cols,
        "window": args.window, "stride": args.stride,
        "cap_rul": args.cap_rul, "val_split": args.val_split,
        "scaler": "StandardScaler",
        "shapes": {"X_train": list(X_train.shape), "X_val": list(X_val.shape), "X_test": list(X_test.shape)}
    }
    (out/"meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved to", out)

if __name__ == "__main__":
    main()
