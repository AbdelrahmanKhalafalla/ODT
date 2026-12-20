"""STEP 6: Decision Transformer training (offline pretraining on logged data).

Loss = cross-entropy on beam actions at every step
     + loc_weight * Huber loss on the auxiliary localization head (GPS target).

Usage:  python train_dt.py --epochs 20 --loc-weight 0.5
Evaluates per split AND per scenario (night 33 / location 31 shift).
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CFG
from dataset import DTSequenceDataset, make_loaders
from models import DecisionTransformer


@torch.no_grad()
def evaluate(model, loader, device, ks=(1, 3, 5)):
    model.eval()
    tot, correct = 0, 0
    topk = {k: 0 for k in ks}
    loc_err, power_loss = [], []
    for rtg, state, act, gps in loader:
        rtg, state, act, gps = (x.to(device) for x in (rtg, state, act, gps))
        logits, loc = model(rtg, state, act.roll(1, dims=1))
        pred = logits.argmax(-1)                                # (B, L)
        correct += (pred == act).sum().item()
        tot += act.numel()
        for k in ks:
            top = logits.topk(k, dim=-1).indices                # (B, L, k)
            topk[k] += (top == act.unsqueeze(-1)).any(-1).sum().item()
        # localization error in normalized coords (convert with norm_stats)
        loc_err.extend((loc - gps).norm(dim=-1).pow(2).tolist())
        # achieved power of predicted beam vs best beam (normalized scale)
        p_pred = state[:, :, :CFG.num_beams].gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        p_best = state[:, :, :CFG.num_beams].gather(-1, act.unsqueeze(-1)).squeeze(-1)
        ratio = ((p_pred + 1e-6) / (p_best + 1e-6)).clamp(min=1e-4)
        power_loss.extend((10 * torch.log10(ratio)).tolist())
    accs = {k: topk[k] / max(tot, 1) for k in ks}
    rmse_norm = float(np.sqrt(np.mean(loc_err)))
    return accs, float(np.mean(power_loss)), rmse_norm, tot


def per_scenario_loaders(batch_size=None):
    """Separate test loaders for the night-shift (33) and location-shift (31)."""
    batch_size = batch_size or CFG.batch_size
    with open(os.path.join(CFG.out_dir, "splits.json")) as f:
        splits = json.load(f)
    out = {}
    for s in CFG.test_scenarios:
        paths = [p for p in splits["test"] if f"traj_s{s}_" in p]
        out[s] = DataLoader(DTSequenceDataset(paths), batch_size=batch_size,
                            shuffle=False, num_workers=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--loc-weight", type=float, default=0.5,
                    help="weight of the auxiliary localization (Huber) loss")
    args = ap.parse_args()
    torch.manual_seed(CFG.seed)
    np.random.seed(CFG.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    loaders = make_loaders()
    model = DecisionTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    loc_loss_fn = torch.nn.HuberLoss()

    best_val = -1.0
    for ep in range(args.epochs):
        model.train()
        for rtg, state, act, gps in loaders["train_dt"]:
            rtg, state, act, gps = (x.to(device) for x in (rtg, state, act, gps))
            logits, loc = model(rtg, state, act.roll(1, dims=1))
            ce = F.cross_entropy(logits.reshape(-1, CFG.num_beams), act.reshape(-1))
            loc_l = loc_loss_fn(loc, gps)
            loss = ce + args.loc_weight * loc_l
            opt.zero_grad()
            loss.backward()
            opt.step()
        accs, ploss, rmse, n = evaluate(model, loaders["val_dt"], device)
        marker = ""
        if accs[1] > best_val:
            best_val = accs[1]
            torch.save(model.state_dict(), os.path.join(CFG.out_dir, "dt_offline.pt"))
            marker = "  <- saved"
        print(f"epoch {ep + 1}: val top1={accs[1]:.3f} top3={accs[3]:.3f} "
              f"top5={accs[5]:.3f} power-loss={ploss:.2f} loc-RMSE(norm)={rmse:.4f}{marker}")

    # final: per-scenario shift evaluation with the best checkpoint
    model.load_state_dict(torch.load(os.path.join(CFG.out_dir, "dt_offline.pt")))
    print("\n=== distribution-shift evaluation (best checkpoint) ===")
    for s, loader in per_scenario_loaders().items():
        accs, ploss, rmse, n = evaluate(model, loader, device)
        tag = "night-shift" if s == "33" else "location-shift"
        print(f"scenario{s} ({tag}): top1={accs[1]:.3f} top3={accs[3]:.3f} "
              f"top5={accs[5]:.3f} power-loss={ploss:.2f} loc-RMSE(norm)={rmse:.4f} (n={n})")
    print("done; best val top-1:", f"{best_val:.3f}")


if __name__ == "__main__":
    main()