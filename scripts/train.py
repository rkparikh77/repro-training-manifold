"""Train small networks on a fixed 10,000-image subset of CIFAR-10 and save their predictions
on fixed probe sets at checkpoints that are dense early in training.

    PYTHONPATH=src python scripts/train.py --grid core              # 4 archs x 2 optimisers x 6 seeds
    PYTHONPATH=src python scripts/train.py --grid variants          # lower lr, weight decay (2 seeds)
    PYTHONPATH=src python scripts/train.py --grid shuffled          # control: shuffled labels
    PYTHONPATH=src python scripts/train.py --grid core --shard 0/2  # split a grid over processes

Per run: runs/<name>.npz (logits on the probes, not committed) and logs/<name>.jsonl (committed).
Finished runs are skipped, so the command can be re-run after an interruption.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from trainmanifold.models import ARCHS, n_params

ROOT = os.environ.get("TM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # TM_ROOT: write somewhere else
DATA = os.environ.get("TM_DATA", os.path.expanduser("~/.cache/repro-training-manifold"))
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
N_TRAIN, N_PROBE, BATCH, EPOCHS, N_CKPT = 10_000, 2_000, 200, 30, 32
BASE_LR = {"sgdn": 0.1, "adam": 1e-3}       # the paper's values for batch size 200
WD = {"sgdn": 1e-3, "adam": 1e-5}           # the paper's non-zero weight-decay values
ARCH_NAMES, OPTS = ("mlp", "allcnn", "resnet", "vit"), ("sgdn", "adam")


def grid(name):
    """List of run configurations (dicts) for a named grid."""
    runs = []
    if name in ("core", "all"):
        runs += [dict(arch=a, opt=o, lr=BASE_LR[o], wd=0.0, seed=s, shuffled=False)
                 for a, o, s in itertools.product(ARCH_NAMES, OPTS, range(6))]
    if name in ("variants", "all"):
        for a, o, s in itertools.product(ARCH_NAMES, OPTS, range(2)):
            runs.append(dict(arch=a, opt=o, lr=BASE_LR[o] * 0.3, wd=0.0, seed=s, shuffled=False))
            runs.append(dict(arch=a, opt=o, lr=BASE_LR[o], wd=WD[o], seed=s, shuffled=False))
    if name in ("shuffled", "all"):
        runs += [dict(arch=a, opt=o, lr=BASE_LR[o], wd=0.0, seed=s, shuffled=True)
                 for a, o, s in itertools.product(ARCH_NAMES, OPTS, range(2))]
    return runs


def run_name(c):
    return f"{c['arch']}_{c['opt']}_lr{c['lr']:g}_wd{c['wd']:g}_s{c['seed']}" + ("_shuf" if c["shuffled"] else "")


def checkpoint_steps(total, n=N_CKPT):
    """0 plus about n steps spaced geometrically from 1 to total: dense early, sparse late."""
    return sorted({0, *np.unique(np.round(np.geomspace(1, total, n)).astype(int)).tolist()})


def balanced(labels, per_class, rng):
    """Indices of `per_class` randomly chosen examples of each class, grouped by class."""
    return np.concatenate([rng.permutation(np.nonzero(labels == c)[0])[:per_class] for c in range(10)])


def load_data(dev):
    """Fixed subsets (seed 0). The train probe is a subset of the images the networks are trained on."""
    tr = torchvision.datasets.CIFAR10(DATA, train=True, download=True)
    te = torchvision.datasets.CIFAR10(DATA, train=False, download=True)
    rng = np.random.default_rng(0)
    ytr, yte = np.array(tr.targets), np.array(te.targets)
    i_train = balanced(ytr, N_TRAIN // 10, rng)
    i_probe = balanced(ytr[i_train], N_PROBE // 10, rng)          # positions inside the train subset
    i_test = balanced(yte, N_PROBE // 10, rng)
    y_shuf = np.random.default_rng(123).integers(0, 10, N_TRAIN)   # the "random task": iid uniform labels
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    prep = lambda a: ((torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255 - m) / s).to(dev)
    d = dict(x=prep(tr.data[i_train]), y=torch.from_numpy(ytr[i_train]).to(dev),
             y_shuf=torch.from_numpy(y_shuf).to(dev), i_probe=torch.from_numpy(i_probe).to(dev),
             x_test=prep(te.data[i_test]), y_test=torch.from_numpy(yte[i_test]).to(dev))
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    np.savez(f"{ROOT}/results/probe.npz", cifar_train_index=i_train[i_probe], cifar_test_index=i_test,
             y_train=ytr[i_train][i_probe], y_train_shuffled=y_shuf[i_probe], y_test=yte[i_test])
    return d


@torch.no_grad()
def warm_up_batchnorm(model, x):
    """Set batch-norm running statistics from data before step 0, so that the untrained network
    predicts close to uniform in eval mode (the fix described in the paper's Appendix C)."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                      # cumulative average over the warm-up batches
    model.train()
    for i in range(5):
        model(x[i * BATCH:(i + 1) * BATCH])
    for m in bns:
        m.momentum = 0.1


@torch.no_grad()
def logits_on(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 1000]) for i in range(0, len(x), 1000)]).float().cpu()


def train_one(c, d, dev):
    name = run_name(c)
    out = f"{ROOT}/runs/{name}.npz"
    if os.path.exists(out):
        return
    torch.manual_seed(c["seed"])
    model = ARCHS[c["arch"]]().to(dev)
    y = d["y_shuf"] if c["shuffled"] else d["y"]
    total = EPOCHS * (N_TRAIN // BATCH)
    opt = (torch.optim.SGD(model.parameters(), c["lr"], momentum=0.9, nesterov=True, weight_decay=c["wd"])
           if c["opt"] == "sgdn" else torch.optim.Adam(model.parameters(), c["lr"], weight_decay=c["wd"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    warm_up_batchnorm(model, d["x"])
    steps, ltr, lte, t0 = checkpoint_steps(total), [], [], time.time()
    gen = torch.Generator().manual_seed(c["seed"])
    x_probe, y_probe = d["x"][d["i_probe"]], y[d["i_probe"]].cpu()
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    log = open(f"{ROOT}/logs/{name}.jsonl", "w")
    log.write(json.dumps(dict(config=c, params=n_params(model), total_steps=total, device=str(dev))) + "\n")
    step = 0
    while True:
        perm = torch.randperm(N_TRAIN, generator=gen).to(dev)      # one epoch, without replacement
        for b in range(N_TRAIN // BATCH):
            if step in steps:
                a, t = logits_on(model, x_probe), logits_on(model, d["x_test"])
                ltr.append(a.numpy()); lte.append(t.numpy())
                rec = dict(step=step, train_loss=F.cross_entropy(a, y_probe).item(),
                           train_err=(a.argmax(1) != y_probe).float().mean().item(),
                           test_loss=F.cross_entropy(t, d["y_test"].cpu()).item(),
                           test_err=(t.argmax(1) != d["y_test"].cpu()).float().mean().item(),
                           seconds=round(time.time() - t0, 2))
                log.write(json.dumps(rec) + "\n"); log.flush()
            if step == total:
                break
            idx = perm[b * BATCH:(b + 1) * BATCH]
            model.train()
            loss = F.cross_entropy(model(d["x"][idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            step += 1
        else:
            continue
        break
    log.close()
    os.makedirs(f"{ROOT}/runs", exist_ok=True)
    np.savez(out, steps=np.array(steps), logits_train=np.stack(ltr), logits_test=np.stack(lte))
    print(f"{name}: {rec['seconds']:.0f}s train_err {rec['train_err']:.3f} test_err {rec['test_err']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="all", choices=["core", "variants", "shuffled", "all"])
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th configuration starting at i")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    data = load_data(dev)
    for cfg in grid(a.grid)[i::n]:
        train_one(cfg, data, dev)
