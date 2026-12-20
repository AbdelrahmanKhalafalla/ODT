"""STEP 3: Supervised beam-classification baseline training loop.

Usage:  python train_baseline.py --epochs 5
Reports: top-1/top-k accuracy, dB power loss vs exhaustive optimum.
"""

import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F

from config import CFG
from dataset import make_loaders
from models import SupervisedBeamTransformer


@torch.no_grad()
def load_power_stats():
    with open(os.path.join(CFG.out_dir, "norm_stats.json")) as f:
        return json.load(f)["power"]


def denormalize_power(p, stats):
    """Invert preprocess.normalize_power back to raw linear received power."""
    p = p * (stats["max"] - stats["min"]) + stats["min"]
    if CFG.power_norm == "global_log":
        p = torch.pow(2.0, p) - 1.0
    return p


def evaluate(model, loader, power_stats, device, ks=(1, 3, 5)):
    """Top-k accuracy and power loss in dB: 10*log10(P[pred] / P[best]),
    using raw linear power of the TARGET step (0 dB = optimal beam)."""
    model.eval()
    correct = {k: 0 for k in ks}
    total = 0
    power_loss_db = []
    for x, y, target_power in loader:
        x, y, target_power = x.to(device), y.to(device), target_power.to(device)
        logits, _ = model(x)
        pred = logits.argmax(-1)
        total += y.numel()
        for k in ks:
            topk = logits.topk(k, dim=-1).indices
            correct[k] += (topk == y.unsqueeze(-1)).any(-1).sum().item()
        raw = denormalize_power(target_power, power_stats)
        achieved = raw.gather(1, pred.unsqueeze(1)).squeeze(1)
        best = raw.gather(1, y.unsqueeze(1)).squeeze(1)
        if (raw <= 0).any():
            raise ValueError("non-positive raw power; check norm_stats.json / CFG.power_norm")
        power_loss_db.extend((10 * torch.log10(achieved / best)).tolist())
    accs = {k: correct[k] / max(total, 1) for k in ks}
    return accs, float(np.mean(power_loss_db)), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=CFG.max_epochs)
    args = ap.parse_args()
    torch.manual_seed(CFG.seed)
    np.random.seed(CFG.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    loaders = make_loaders()
    power_stats = load_power_stats()
    model = SupervisedBeamTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    loc_loss_fn = torch.nn.HuberLoss()  # aux localization loss (GPS noise robust)

    best_val = -1.0
    for ep in range(args.epochs):
        model.train()
        for x, y, _ in loaders["train"]:
            # gps targets come from the same window; recompute here cheaply:
            # skeleton uses aux loc loss only when dataset exposes it (see TODO)
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        accs, ploss, n = evaluate(model, loaders["val"], power_stats, device)
        marker = ""
        if accs[1] > best_val:
            best_val = accs[1]
            torch.save(model.state_dict(), os.path.join(CFG.out_dir, "sup_baseline.pt"))
            marker = "  <- saved"
        print(f"epoch {ep + 1}: val top1={accs[1]:.3f} top3={accs[3]:.3f} "
              f"top5={accs[5]:.3f} power-loss={ploss:.2f} dB{marker}")

    # final test on night (33) and unseen location (31) separately
    for s, tag in [("33", "night-shift"), ("31", "location-shift")]:
        pass  # TODO: build per-scenario test loaders and report per scenario
    print("done; best val top-1:", f"{best_val:.3f}")


if __name__ == "__main__":
    main()