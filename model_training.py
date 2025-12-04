#!/usr/bin/env python3
import argparse, json, math, os, random, sys, platform
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    d = (y_pred - y_true).astype(np.float64)
    s = np.where(d < 0, np.exp(-d/13.0) - 1.0, np.exp(d/10.0) - 1.0)
    return float(s.sum())

class CNNLSTM(nn.Module):
    def __init__(self, in_ch, hidden_cnn=64, lstm_h=64, bi=True, p=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, hidden_cnn, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_cnn, hidden_cnn, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(p)
        )
        self.lstm = nn.LSTM(hidden_cnn, lstm_h, batch_first=True, bidirectional=bi)
        out_h = lstm_h * (2 if bi else 1)
        self.head = nn.Sequential(
            nn.Linear(out_h, out_h//2),
            nn.ReLU(),
            nn.Linear(out_h//2, 1)
        )
    def forward(self, x):
        x = x.transpose(1,2)
        h = self.conv(x).transpose(1,2)
        out, _ = self.lstm(h)
        last = out[:,-1,:]
        return self.head(last).squeeze(-1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TinyTransformer(nn.Module):
    def __init__(self, in_ch, d_model=128, nhead=4, nlayers=3, p=0.3):
        super().__init__()
        self.inp = nn.Linear(in_ch, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4*d_model,
            dropout=p,
            batch_first=True
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.pos = PositionalEncoding(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Linear(d_model//2, 1)
        )
    def forward(self, x):
        h = self.inp(x)
        h = self.pos(h)
        z = self.enc(h)
        last = z[:,-1,:]
        return self.head(last).squeeze(-1)

def nasa_score_loss_torch(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    d = y_pred - y_true
    pos = torch.exp(d / 10.0) - 1.0
    neg = torch.exp(-d / 13.0) - 1.0
    return torch.where(d >= 0, pos, neg).mean()

def train_one(model, loaders, epochs=80, lr=5e-4, device="cpu",
              loss_name="huber", huber_delta=1.0, nasa_aux=0.0,
              eta_min=1e-5, patience=10, weight_decay=0.005):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    if loss_name == "huber":
        criterion = nn.HuberLoss(delta=huber_delta)
    else:
        criterion = nn.MSELoss()

    best = {"rmse": float('inf'), "state": None, "epoch": 0}
    no_improve = 0

    train_rmse_list = []
    val_rmse_list   = []

    for ep in range(1, epochs+1):
        model.train()
        preds_tr, gts_tr = [], []
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            if nasa_aux > 0:
                loss = loss + nasa_aux * nasa_score_loss_torch(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            preds_tr.append(pred.cpu().detach().numpy())
            gts_tr.append(yb.cpu().detach().numpy())
        scheduler.step()

        preds_tr_np = np.concatenate(preds_tr)
        gts_tr_np   = np.concatenate(gts_tr)
        train_rmse = float(np.sqrt(((preds_tr_np - gts_tr_np)**2).mean()))
        train_rmse_list.append(train_rmse)

        model.eval()
        preds_val, gts_val = [], []
        with torch.no_grad():
            for xb, yb in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device)
                pv = model(xb)
                preds_val.append(pv.cpu().numpy())
                gts_val.append(yb.cpu().numpy())
        preds_val_np = np.concatenate(preds_val)
        gts_val_np   = np.concatenate(gts_val)
        val_rmse = float(np.sqrt(((preds_val_np - gts_val_np)**2).mean()))
        val_rmse_list.append(val_rmse)

        print(f"Epoch {ep:03d}  train RMSE={train_rmse:.3f}  val RMSE={val_rmse:.3f}  best={best['rmse']:.3f} (epoch {best['epoch']})  LR={scheduler.get_last_lr()[0]:.2e}")

        if val_rmse < best["rmse"] - 1e-4:
            best = {"rmse": val_rmse, "state": model.state_dict(), "epoch": ep}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {ep}")
            break

    model.load_state_dict(best["state"])
    return model, train_rmse_list, val_rmse_list

def evaluate(model, loader, device="cpu"):
    model.to(device)
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pv = model(xb)
            preds.append(pv.cpu().numpy())
            gts.append(yb.cpu().numpy())
    preds_np = np.concatenate(preds)
    gts_np   = np.concatenate(gts)
    rmse = float(np.sqrt(((preds_np - gts_np)**2).mean()))
    mae  = float(np.mean(np.abs(preds_np - gts_np)))
    score = nasa_score(gts_np, preds_np)
    return {"RMSE": rmse, "MAE": mae, "NASA_score": score}

def dump_preds(model, loader, device, out_path: str):
    model.to(device)
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pv = model(xb)
            preds.append(pv.cpu().numpy())
            gts.append(yb.cpu().numpy())
    preds_np = np.concatenate(preds)
    gts_np   = np.concatenate(gts)
    np.savez(out_path, y_true=gts_np, y_pred=preds_np)
    print(f"Saved predictions to {out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc-dir",   required=True)
    parser.add_argument("--model",      choices=["cnn_lstm","transformer"], required=True)
    parser.add_argument("--epochs",     type=int,   default=80)
    parser.add_argument("--batch",      type=int,   default=128)
    parser.add_argument("--lr",         type=float, default=5e-4)
    parser.add_argument("--device",     default="cpu")
    parser.add_argument("--weight-decay",type=float, default=0.005)
    parser.add_argument("--cnn-ch",     type=int,   default=128)
    parser.add_argument("--lstm-h",     type=int,   default=128)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--d-model",    type=int,   default=128)
    parser.add_argument("--nhead",      type=int,   default=4)
    parser.add_argument("--nlayers",    type=int,   default=3)
    parser.add_argument("--loss",       choices=["huber","mse"], default="huber")
    parser.add_argument("--huber-delta",type=float, default=1.0)
    parser.add_argument("--nasa-aux",   type=float, default=0.2)
    parser.add_argument("--eta-min",    type=float, default=1e-5)
    parser.add_argument("--patience",   type=int,   default=10)
    parser.add_argument("--save",       type=str,   default="")
    parser.add_argument("--preds-out",  type=str,   default="")
    parser.add_argument("--report-out", type=str,   default="")
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    proc = Path(args.proc_dir)
    Xtr = np.load(proc/"X_train.npy"); ytr = np.load(proc/"y_train.npy")
    Xva = np.load(proc/"X_val.npy");   yva = np.load(proc/"y_val.npy")
    Xte = np.load(proc/"X_test.npy");  yte = np.load(proc/"y_test.npy")

    ds_train = TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                             torch.tensor(ytr, dtype=torch.float32))
    ds_val   = TensorDataset(torch.tensor(Xva, dtype=torch.float32),
                             torch.tensor(yva, dtype=torch.float32))
    ds_test  = TensorDataset(torch.tensor(Xte, dtype=torch.float32),
                             torch.tensor(yte, dtype=torch.float32))

    loader_train = DataLoader(ds_train, batch_size=args.batch, shuffle=True, drop_last=False)
    loader_val   = DataLoader(ds_val,   batch_size=args.batch, shuffle=False, drop_last=False)
    loader_test  = DataLoader(ds_test,  batch_size=args.batch, shuffle=False, drop_last=False)

    loaders = {"train": loader_train, "val": loader_val, "test": loader_test}

    in_ch = Xtr.shape[-1]
    if args.model == "cnn_lstm":
        model = CNNLSTM(in_ch=in_ch,
                        hidden_cnn=args.cnn_ch,
                        lstm_h=args.lstm_h,
                        bi=True,
                        p=args.dropout)
    else:
        model = TinyTransformer(in_ch=in_ch,
                                d_model=args.d_model,
                                nhead=args.nhead,
                                nlayers=args.nlayers,
                                p=args.dropout)

    model, train_rmse_list, val_rmse_list = train_one(
        model, loaders,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        loss_name=args.loss,
        huber_delta=args.huber_delta,
        nasa_aux=args.nasa_aux,
        eta_min=args.eta_min,
        patience=args.patience,
        weight_decay=args.weight_decay
    )

    metrics = evaluate(model, loaders["test"], device=args.device)
    print("TEST metrics:", metrics)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "args": vars(args)}, args.save)
        print("Model saved to", args.save)

    if args.preds_out:
        dump_preds(model, loaders["test"], args.device, args.preds_out)

    report = {
        "metrics": metrics,
        "args":    vars(args),
        "shapes": {"train": list(Xtr.shape), "val": list(Xva.shape), "test": list(Xte.shape)},
        "epoch_metrics": {"train_rmse": train_rmse_list, "val_rmse": val_rmse_list},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__, "device": args.device, "platform": platform.platform()}
    }
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(json.dumps(report, indent=2))
        print("Report saved to", args.report_out)

if __name__ == "__main__":
    main()
