"""Run the experiment grid (6 augmentations x 3 sizes x 3 seeds = 54 runs).

  python -m src.run_experiments --smoke     tiny end-to-end check
  python -m src.run_experiments --pilot     time one epoch, estimate total runtime
  python -m src.run_experiments             run everything (skips finished runs, so it can resume)
"""
import argparse
import itertools
import json

import pandas as pd

from . import config as C


def grid(augs=None, fracs=None, seeds=None):
    return list(itertools.product(fracs or C.TRAIN_FRACTIONS, seeds or C.SEEDS, augs or C.AUGMENTATIONS))


def runs_csv():
    return C.RESULTS_DIR / "runs.csv"


def finished():
    if not runs_csv().exists():
        return set()
    return set(pd.read_csv(runs_csv())["run_id"])


def save_run(res):
    (C.RESULTS_DIR / "runs").mkdir(parents=True, exist_ok=True)
    (C.RESULTS_DIR / "runs" / f"{res['run_id']}.json").write_text(json.dumps(res, indent=1))
    row = {k: v for k, v in res.items() if k != "history"}
    new = pd.DataFrame([row])
    if runs_csv().exists():
        new = pd.concat([pd.read_csv(runs_csv()), new]).drop_duplicates("run_id", keep="last")
    new.to_csv(runs_csv(), index=False)


def smoke():
    from PIL import Image
    from .augment import get_transform
    from .data import build_cache, get_split
    from .train import run_one
    sp = get_split()
    arr = build_cache(sp)
    img = Image.fromarray(arr[0].copy())
    for a in C.AUGMENTATIONS:
        t = get_transform(a, C.IMG_SIZE, True)(img)
        assert tuple(t.shape) == (3, C.IMG_SIZE, C.IMG_SIZE), a
        print("augmentation ok:", a)
    res = run_one("randaugment", 0.10, 0, epochs=1, max_train=64, max_eval=64, smoke=True)
    print("SMOKE TEST PASSED. val_acc on 64 images:", round(res["val_acc"], 3))


def pilot():
    from .data import get_split
    from .train import get_device, run_one
    big = max(C.TRAIN_FRACTIONS)
    print(f"Pilot: 1 epoch of randaugment at {big:.0%} of the train pool on {get_device()} ...")
    res = run_one("randaugment", big, 0, epochs=1, smoke=True)
    sp = get_split()
    pool = (sp["split"] == "train").sum()
    sec_per_img = res["train_seconds"] / res["n_train"]
    val_per_img = res["val_seconds"] / res["n_val"]
    total = 0.0
    for f, _, _ in grid():
        total += (sec_per_img * f * pool + val_per_img * res["n_val"]) * C.EPOCHS
    print(f"\nMeasured: {res['train_seconds']:.0f}s train + {res['val_seconds']:.0f}s val for one epoch "
          f"({res['n_train']} images).")
    print(f"ESTIMATED TOTAL for {len(grid())} runs x {C.EPOCHS} epochs: {total / 3600:.1f} hours")
    print("(first epoch includes start-up cost and randaugment is a heavy transform, so this leans high)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--list", action="store_true", help="show planned runs and exit")
    ap.add_argument("--aug", nargs="+")
    ap.add_argument("--frac", nargs="+", type=float)
    ap.add_argument("--seed", nargs="+", type=int)
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    if a.pilot:
        return pilot()
    todo = grid(a.aug, a.frac, a.seed)
    if a.list:
        for f, s, au in todo:
            print(C.run_id(au, f, s))
        return print(len(todo), "runs")
    from .train import run_one
    done = finished()
    for i, (f, s, au) in enumerate(todo, 1):
        rid = C.run_id(au, f, s)
        if rid in done:
            print(f"skip {rid} (already done)")
            continue
        print(f"=== run {i}/{len(todo)}: {rid}")
        save_run(run_one(au, f, s))


if __name__ == "__main__":
    main()
