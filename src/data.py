"""Data handling that needs no PyTorch: table, duplicate-safe split, subsets, image cache."""
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from . import config as C

try:
    from tqdm import tqdm
except ImportError:                          # progress bars are optional
    def tqdm(x, **kw):
        return x


def load_table():
    df = pd.read_csv(C.DATA_DIR / "train.csv")
    df["path"] = [str(C.DATA_DIR / "train_images" / l / i) for l, i in zip(df.label, df.image_id)]
    return df


def classes_of(df):
    return sorted(df["label"].unique())


def add_hashes(df):
    """MD5 of each file, cached. Byte-identical images share a hash."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = C.CACHE_DIR / "hashes.csv"
    if f.exists():
        h = pd.read_csv(f)
        if set(h.image_id) == set(df.image_id):
            return df.merge(h, on="image_id")
    hashes = []
    for p in tqdm(df["path"], desc="hashing"):
        with open(p, "rb") as fh:
            hashes.append(hashlib.md5(fh.read()).hexdigest())
    out = df.copy()
    out["md5"] = hashes
    out[["image_id", "md5"]].to_csv(f, index=False)
    return out


def get_split():
    """Fixed, stratified train/val/test split. Identical images always land in the same split."""
    f = C.CACHE_DIR / "split.csv"
    if f.exists():
        return pd.read_csv(f)
    df = add_hashes(load_table())
    rng = np.random.RandomState(C.SPLIT_SEED)
    groups = df.groupby("md5").agg(label=("label", "first"), n=("image_id", "size")).reset_index()
    cut_train, cut_val = C.SPLIT_FRACS[0], C.SPLIT_FRACS[0] + C.SPLIT_FRACS[1]
    split_of = {}
    for _, g in groups.groupby("label"):
        g = g.iloc[rng.permutation(len(g))]
        cum = g["n"].cumsum().values / g["n"].sum()
        for h, c in zip(g["md5"], cum):
            split_of[h] = "train" if c <= cut_train else ("val" if c <= cut_val else "test")
    df["split"] = df["md5"].map(split_of)
    df.to_csv(f, index=False)
    return df


def subset_indices(split_df, frac, seed):
    """Stratified training subset. Depends only on (frac, seed), so every augmentation
    strategy sees exactly the same images -> fair paired comparison."""
    train = split_df[split_df["split"] == "train"]
    rng = np.random.RandomState(1000 + seed)
    keep = []
    for _, g in train.groupby("label"):
        n = max(1, int(round(frac * len(g))))
        keep.extend(rng.choice(g.index.values, size=n, replace=False))
    return np.sort(np.array(keep))


def build_cache(split_df):
    """Resize every image once to IMG_SIZE x IMG_SIZE and store as one uint8 array on disk."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arr_path = C.CACHE_DIR / f"images_{C.IMG_SIZE}.npy"
    done = C.CACHE_DIR / f"images_{C.IMG_SIZE}.done"
    if done.exists() and arr_path.exists():
        return np.load(arr_path, mmap_mode="r")
    arr = np.lib.format.open_memmap(arr_path, mode="w+", dtype=np.uint8,
                                    shape=(len(split_df), C.IMG_SIZE, C.IMG_SIZE, 3))
    for i, p in enumerate(tqdm(split_df["path"], desc="caching images")):
        with Image.open(p) as im:
            arr[i] = np.asarray(im.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BILINEAR))
    arr.flush()
    done.write_text("ok")
    return np.load(arr_path, mmap_mode="r")
