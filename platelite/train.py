# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""python -m platelite.train --epochs 12"""

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .evaluate import predict, report
from .log import setup_logging
from .model import PlateNet, loss_fn

logger = logging.getLogger(__name__)


def gpu_augment(x):
    """Cheap extra variety so repeated epochs never show identical pixels."""
    b, dev = len(x), x.device
    ang = torch.randn(b, device=dev) * 0.05
    sx, sy = (1 + (torch.rand(2, b, device=dev) - 0.5) * 0.16)
    tx, ty = (torch.rand(2, b, device=dev) - 0.5) * 0.1
    theta = torch.stack([torch.stack([sx * ang.cos(), -ang.sin(), tx], 1), torch.stack([ang.sin(), sy * ang.cos(), ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = x + torch.randn_like(x) * torch.rand(b, 1, 1, 1, device=dev) * 0.04
    flip = torch.rand(b, 1, 1, 1, device=dev) < 0.08  # polarity: light-on-dark plates
    return torch.where(flip, 1 - x, x).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/v0"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", type=Path, help="checkpoint to fine-tune from")
    a = ap.parse_args()
    setup_logging("train")

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    X = np.load(a.data / "train/images.npy", mmap_mode="r")
    Y = torch.from_numpy(np.load(a.data / "train/labels.npy")).long().cuda()
    Xt, Yt = np.load(a.data / "test/images.npy"), np.load(a.data / "test/labels.npy")

    net = PlateNet().cuda().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, weights_only=True))
    ema = copy.deepcopy(net).eval()
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": rest, "weight_decay": 0}], a.lr)
    steps = len(X) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps, pct_start=0.08)

    best, n_step = -1.0, 0
    for ep in range(a.epochs):
        net.train()
        t, tot = time.time(), torch.zeros((), device="cuda")
        perm = np.random.default_rng(ep).permutation(len(X))
        for s in range(steps):
            idx = np.sort(perm[s * a.batch : (s + 1) * a.batch])  # sorted: faster disk reads
            x = torch.from_numpy(X[idx]).cuda(non_blocking=True).float().div_(255).unsqueeze(1)
            y = Y[torch.from_numpy(idx).cuda()]
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(net(gpu_augment(x).contiguous(memory_format=torch.channels_last)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += loss.detach()
            n_step += 1
            if (s + 1) % 200 == 0:
                torch.cuda.synchronize()
                logger.info("ep %02d  step %d/%d  %.0f img/s", ep + 1, s + 1, steps, (s + 1) * a.batch / (time.time() - t))
            d = min(0.999, n_step / (n_step + 20))
            with torch.no_grad():
                for e, p in zip(ema.state_dict().values(), net.state_dict().values()):
                    e.lerp_(p, 1 - d) if e.is_floating_point() else e.copy_(p)
        acc = report(predict(ema, Xt), Yt)["plate_acc"]
        logger.info(f"ep {ep + 1:02d}  loss {tot.item() / steps:.3f}  unseen-font plate acc {acc:.4f}  {time.time() - t:.0f}s")
        torch.save(ema.state_dict(), a.out / "last.pt")
        if acc > best:
            best = acc
            torch.save(ema.state_dict(), a.out / "best.pt")
    logger.info("best plate acc %.4f", best)


if __name__ == "__main__":
    main()
