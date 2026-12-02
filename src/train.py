"""Training and evaluation of one ResNet18 run. Needs PyTorch."""
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from . import config as C
from .augment import get_transform
from .data import build_cache, classes_of, get_split, subset_indices
from .model import build_resnet18


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PaddyDataset(Dataset):
    """Keeps only the cache FILE PATH. Each worker opens the cache itself, so the 1.5 GB
    image array is never copied into every worker process."""

    def __init__(self, arr, rows, labels, transform):
        self.path = str(arr.filename)
        self.arr = None
        self.rows, self.labels, self.transform = rows, labels, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        img = Image.fromarray(np.asarray(self.arr[self.rows[i]]))
        return self.transform(img), int(self.labels[i])


def make_loader(arr, rows, labels, aug, train, seed=0):
    ds = PaddyDataset(arr, rows, labels, get_transform(aug, C.IMG_SIZE, train))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=train, generator=g if train else None,
                      num_workers=C.NUM_WORKERS, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    amp = dev.type == "cuda"
    crit = nn.CrossEntropyLoss(reduction="sum")
    preds, loss, n = [], 0.0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(device_type=dev.type, enabled=amp):
            out = model(x)
        loss += crit(out.float(), y).item()
        n += len(y)
        preds.append(out.argmax(1).cpu().numpy())
    return np.concatenate(preds), loss / max(n, 1)


def ckpt_path(run_id):
    p = C.CACHE_DIR / "ckpt"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{run_id}.pt"


def run_one(aug, frac, seed, epochs=None, max_train=None, max_eval=None, smoke=False):
    """Train one configuration. The model is selected by best validation macro-F1.
    The test set is NOT touched here."""
    epochs = epochs or C.EPOCHS
    dev = get_device()
    amp = dev.type == "cuda"
    sp = get_split()
    classes = classes_of(sp)
    cidx = {c: i for i, c in enumerate(classes)}
    y = sp["label"].map(cidx).values
    arr = build_cache(sp)

    tr = subset_indices(sp, frac, seed)
    va = sp.index[sp["split"] == "val"].values
    if max_train:
        tr = np.sort(np.random.RandomState(0).choice(tr, size=min(max_train, len(tr)), replace=False))
    if max_eval:
        va = np.sort(np.random.RandomState(0).choice(va, size=min(max_eval, len(va)), replace=False))

    set_seed(seed)
    tl = make_loader(arr, tr, y[tr], aug, True, seed)
    vl = make_loader(arr, va, y[va], "none", False)
    model = build_resnet18(len(classes), C.PRETRAINED).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    crit = nn.CrossEntropyLoss()

    rid = ("smoke_" if smoke else "") + C.run_id(aug, frac, seed)
    best = dict(f1=-1.0, acc=0.0, epoch=0)
    history, t_train, t_val = [], 0.0, 0.0
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0
        for x, yb in tl:
            x, yb = x.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                loss = crit(model(x).float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(yb)
            cnt += len(yb)
        sched.step()
        t_train += time.time() - t0

        t0 = time.time()
        pred, vloss = predict(model, vl, dev)
        t_val += time.time() - t0
        acc = float((pred == y[va]).mean())
        f1 = float(f1_score(y[va], pred, average="macro"))
        history.append(dict(epoch=ep, train_loss=tot / cnt, val_loss=vloss, val_acc=acc, val_f1=f1))
        print(f"[{rid}] epoch {ep}/{epochs} train_loss={tot / cnt:.3f} val_acc={acc:.3f} val_f1={f1:.3f}", flush=True)
        if f1 > best["f1"]:
            best = dict(f1=f1, acc=acc, epoch=ep)
            torch.save(model.state_dict(), ckpt_path(rid))

    return dict(run_id=rid, aug=aug, frac=frac, seed=seed, n_train=len(tr), n_val=len(va),
                epochs=epochs, best_epoch=best["epoch"], val_acc=best["acc"], val_f1=best["f1"],
                train_seconds=t_train, val_seconds=t_val, history=history)
