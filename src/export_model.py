"""Copy the chosen run's weights and class list into website/model/.

  python -m src.export_model --run-id geometric_color_f50_s0
"""
import argparse
import json
import shutil

from . import config as C
from .data import classes_of, get_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    out = C.ROOT / "website" / "model"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(C.CACHE_DIR / "ckpt" / f"{a.run_id}.pt", out / "best_model.pt")
    (out / "classes.json").write_text(json.dumps(classes_of(get_split())))
    print("Exported to", out)


if __name__ == "__main__":
    main()
