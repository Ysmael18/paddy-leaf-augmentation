"""Open the TEST set. Run only after every planned run has finished.

  python -m src.evaluate_test --confirm
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from . import config as C
from .data import build_cache, classes_of, get_split
from .model import build_resnet18
from .train import ckpt_path, get_device, make_loader, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="I understand the test set is used once")
    ap.add_argument("--force", action="store_true", help="evaluate even if runs are missing")
    a = ap.parse_args()
    runs = pd.read_csv(C.RESULTS_DIR / "runs.csv").drop_duplicates("run_id", keep="last")
    planned = len(C.AUGMENTATIONS) * len(C.TRAIN_FRACTIONS) * len(C.SEEDS)
    if len(runs) < planned and not a.force:
        raise SystemExit(f"Only {len(runs)} of {planned} runs finished. Finish them first.")
    if not a.confirm:
        raise SystemExit("Add --confirm to open the test set.")

    sp = get_split()
    cidx = {c: i for i, c in enumerate(classes_of(sp))}
    y = sp["label"].map(cidx).values
    te = sp.index[sp["split"] == "test"].values
    arr = build_cache(sp)
    dev = get_device()
    loader = make_loader(arr, te, y[te], "none", False)
    (C.RESULTS_DIR / "test_preds").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in runs.itertuples():
        model = build_resnet18(len(cidx), pretrained=False).to(dev)
        model.load_state_dict(torch.load(ckpt_path(r.run_id), map_location=dev))
        pred, _ = predict(model, loader, dev)
        np.save(C.RESULTS_DIR / "test_preds" / f"{r.run_id}.npy", pred)
        rows.append(dict(run_id=r.run_id, aug=r.aug, frac=r.frac, seed=r.seed,
                         acc=float((pred == y[te]).mean()),
                         f1=float(f1_score(y[te], pred, average="macro"))))
        print(rows[-1])
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "test_results.csv", index=False)
    print("Saved results/test_results.csv. Now run: python -m src.analyze --split test")


if __name__ == "__main__":
    main()
