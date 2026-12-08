"""Post hoc check: are the exploded early ResNet/SGD predictions an eval-mode batch-norm effect?

    PYTHONPATH=src:scripts python scripts/diagnose_batchnorm.py > logs/diagnose_batchnorm.txt

Repeats the first 27 steps of resnet / SGD / seed 0 and prints the loss on the train probe computed
(a) in eval mode with running statistics, as in train.py and in the authors' runner.py, and
(b) in train mode with the statistics of the probe batch itself (on a copy, so nothing is disturbed).
"""
import copy

import torch
import torch.nn.functional as F

import train
from trainmanifold.models import ARCHS

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
d = train.load_data(dev)
torch.manual_seed(0)
model = ARCHS["resnet"]().to(dev)
opt = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, nesterov=True)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1500)
train.warm_up_batchnorm(model, d["x"])
perm = torch.randperm(train.N_TRAIN, generator=torch.Generator().manual_seed(0)).to(dev)
xp, yp = d["x"][d["i_probe"]], d["y"][d["i_probe"]]
print("step  eval_mode_loss  train_mode_loss  minibatch_loss")
for step in range(28):
    with torch.no_grad():
        model.eval()
        ev = F.cross_entropy(model(xp), yp).item()
        tr = F.cross_entropy(copy.deepcopy(model).train()(xp), yp).item()
    idx = perm[step * train.BATCH:(step + 1) * train.BATCH]
    model.train()
    loss = F.cross_entropy(model(d["x"][idx]), d["y"][idx])
    print(f"{step:4d}  {ev:14.2f}  {tr:15.2f}  {loss.item():14.2f}")
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
