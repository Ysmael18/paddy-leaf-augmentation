"""Central settings. Change values here (or with environment variables), nowhere else."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _find_data():
    env = os.environ.get("PADDY_DATA")
    cands = [Path(env)] if env else []
    cands += [ROOT / "data_raw",
              ROOT / "data_raw" / "paddy-disease-classification",
              Path("/kaggle/input/paddy-disease-classification")]
    for c in cands:
        if (c / "train.csv").exists():
            return c
    return cands[0]


DATA_DIR = _find_data()                     # must contain train.csv and train_images/
CACHE_DIR = Path(os.environ.get("PADDY_CACHE", ROOT / "cache"))
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# ---- study design (confirm these with your adviser) ----
SPLIT_SEED = 42
SPLIT_FRACS = (0.70, 0.15, 0.15)            # train pool / validation / test
AUGMENTATIONS = ["none", "geometric", "color", "noise_blur",
                 "geometric_color", "randaugment_erasing"]
LABELS = {"none": "A0 none", "geometric": "A1 geometric", "color": "A2 photometric",
          "noise_blur": "A3 noise+blur", "geometric_color": "A4 geometric+photometric",
          "randaugment_erasing": "A5 RandAugment+erasing"}
TRAIN_FRACTIONS = [0.10, 0.25, 1.00]        # share of the train pool
SEEDS = [0, 1, 2]

# ---- training settings ----
IMG_SIZE = int(os.environ.get("PADDY_IMG", 224))
EPOCHS = int(os.environ.get("PADDY_EPOCHS", 15))
BATCH_SIZE = int(os.environ.get("PADDY_BATCH", 32))
LR = 3e-4
WEIGHT_DECAY = 1e-4
PRETRAINED = os.environ.get("PADDY_PRETRAINED", "1") == "1"   # ImageNet weights (needs internet once)
NUM_WORKERS = int(os.environ.get("PADDY_WORKERS", min(4, os.cpu_count() or 1)))
PRIMARY_METRIC = "f1"                       # macro F1 is the main metric (proposal)


def run_id(aug, frac, seed):
    return f"{aug}_f{int(round(frac * 100))}_s{seed}"
