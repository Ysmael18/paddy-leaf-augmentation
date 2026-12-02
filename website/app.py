"""Paddy leaf disease classifier and management guide.   Run:  streamlit run website/app.py
Pages: Classify a leaf | Disease guide | About
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PADDY_IMG", "112")                       # image size used in training
os.environ.setdefault("PADDY_CACHE", str(Path.home() / "paddy_cache"))
IMG_SIZE = int(os.environ["PADDY_IMG"])
CACHE = Path(os.environ["PADDY_CACHE"])
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RES = HERE / "results" if (HERE / "results" / "summary_test.csv").exists() else ROOT / "results"
MODEL_PATH, CLASSES_PATH, RUN_ID_PATH = (HERE / "model" / "best_model.pt",
                                         HERE / "model" / "classes.json", HERE / "model" / "run_id.txt")
from advice import ADVICE  # noqa: E402

st.set_page_config(page_title="Paddy Leaf Disease Guide", page_icon="🌾", layout="wide")

DISCLAIMER = ("This guide summarises published extension material and an image classifier that can be wrong. "
              "It is not a diagnosis or a prescription. For pesticide choice, dose and timing, follow the product "
              "label and ask your municipal agriculture office or PhilRice. The site names no products or doses on purpose.")


def pretty(name):
    return name.replace("_", " ").capitalize()


def find_model():
    """Returns (weights_path, class_list, run_id), or None. Uses website/model if present,
    otherwise the best-validation run saved in the cache."""
    if MODEL_PATH.exists() and CLASSES_PATH.exists():
        rid = RUN_ID_PATH.read_text().strip() if RUN_ID_PATH.exists() else "exported model"
        return MODEL_PATH, json.loads(CLASSES_PATH.read_text()), rid
    runs, split = ROOT / "results" / "runs.csv", CACHE / "split.csv"
    if runs.exists() and split.exists():
        r = pd.read_csv(runs)
        if len(r):
            rid = r.loc[r["val_f1"].idxmax(), "run_id"]
            ck = CACHE / "ckpt" / f"{rid}.pt"
            if ck.exists():
                return ck, sorted(pd.read_csv(split)["label"].unique()), rid
    return None


def status_rows():
    rows = []
    try:
        import torch
        rows.append(("PyTorch", True, torch.__version__))
    except Exception as e:
        rows.append(("PyTorch", False, str(e)))
    m = find_model()
    rows.append(("Trained model", m is not None, m[2] if m else "not found"))
    rows.append(("Result files", (RES / "summary_test.csv").exists(), str(RES)))
    rows.append(("Test images", (CACHE / "split.csv").exists(), str(CACHE)))
    return rows


@st.cache_resource
def load_model():
    import torch
    import torch.nn as nn
    from torchvision import models
    weights, classes, _ = find_model()
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    return model, classes


def predict(image):
    import torch
    from torchvision import transforms
    model, classes = load_model()
    tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    with torch.no_grad():
        probs = torch.softmax(model(tf(image).unsqueeze(0)), dim=1)[0]
    return [(classes[i], float(probs[i])) for i in probs.argsort(descending=True).tolist()]


def render_advice(key):
    a = ADVICE.get(key)
    if a is None:
        st.info("No advice entry for this class.")
        return
    st.subheader(a["name"])
    st.caption(f"{a['type']}. Strength of the evidence behind this advice: {a['evidence']}.")
    st.markdown("**What to look for**\n" + "\n".join(f"- {x}" for x in a["look_for"]))
    st.markdown("**What you can do**\n" + "\n".join(f"- {x}" for x in a["do"]))
    if a["note"]:
        st.info(a["note"])
    if a["sources"]:
        st.markdown("**Sources**\n" + "\n".join(f"- [{t}]({u})" for t, u in a["sources"]))


# ----------------------------------------------------------------------------- Classify a leaf
def show_prediction(img, true_label=None):
    left, right = st.columns(2)
    left.image(img, caption="Leaf image", width=380)
    try:
        results = predict(img)
    except Exception as e:
        right.error(f"Prediction failed: {e}")
        return
    top, p = results[0]
    right.subheader(f"Result: {pretty(top)}")
    right.write(f"Confidence: {p:.1%}")
    if true_label is not None:
        if top == true_label:
            right.success(f"Correct. The true class is {pretty(true_label)}.")
        else:
            right.error(f"Wrong. The true class is {pretty(true_label)}.")
    if p < 0.6:
        right.warning("Low confidence. The photo may be unclear or not a paddy leaf. Check with an expert before acting.")
    right.bar_chart(pd.DataFrame({"Probability": [q for _, q in results[:5]]},
                                 index=[pretty(c) for c, _ in results[:5]]))
    st.divider()
    render_advice(top)
    st.caption(DISCLAIMER)


def page_classify():
    st.title("Classify a paddy leaf")
    found = find_model()
    if found is None:
        st.error("No trained model found. See the System check in the sidebar.")
        return
    st.write("Choose a leaf image. The site names the most likely disease and shows what to do about it.")
    split_path = CACHE / "split.csv"
    modes = (["Pick a test-set image"] if split_path.exists() else []) + ["Upload a photo"]
    mode = st.radio("Image source", modes, horizontal=True)
    if mode == "Pick a test-set image":
        sp = pd.read_csv(split_path)
        sp = sp[sp["split"] == "test"]
        cls = st.selectbox("Disease class", sorted(sp["label"].unique()), format_func=pretty)
        sub = sp[sp["label"] == cls].reset_index(drop=True)
        if "clf_seed" not in st.session_state:
            st.session_state["clf_seed"] = 0
        if st.button("Show another image"):
            st.session_state["clf_seed"] += 1
        row = sub.iloc[np.random.RandomState(st.session_state["clf_seed"]).randint(len(sub))]
        try:
            img = Image.open(row["path"]).convert("RGB")
        except Exception as e:
            st.error(f"Could not open {row['path']}: {e}")
            return
        st.caption(f"{row['image_id']} (test split: never used for training or model selection)")
        show_prediction(img, cls)
    else:
        up = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"], key="clf")
        if up:
            try:
                img = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
            except Exception:
                st.error("That file could not be read as an image.")
                return
            show_prediction(img)
        else:
            st.info("If the file dialog does not open, use 'Pick a test-set image' above.")


# ----------------------------------------------------------------------------- Disease guide
def page_guide():
    st.title("Disease guide")
    st.write("What to look for and what to do for each of the ten classes the classifier knows.")
    overview = pd.DataFrame([{"Class": a["name"], "Type": a["type"], "Evidence": a["evidence"]}
                             for a in ADVICE.values()])
    st.dataframe(overview, hide_index=True)
    key = st.selectbox("Choose a class", list(ADVICE), format_func=lambda k: ADVICE[k]["name"])
    render_advice(key)
    st.caption(DISCLAIMER)


# ----------------------------------------------------------------------------- About
def page_about():
    st.title("About this site")
    st.write("This site classifies a paddy leaf photo into one of ten classes (nine diseases or pests, plus healthy) "
             "and shows management advice for the predicted class. The advice comes from published extension "
             "sources (PhilRice, IRRI Rice Knowledge Bank material, TNAU and others), listed on each disease page.")
    st.subheader("The classifier")
    st.write("A ResNet18 network pretrained on ImageNet and fine-tuned on the Paddy Doctor dataset (10,407 labelled "
             "images, obtained through the Kaggle competition). Images are split once into training, validation and "
             "test sets (70/15/15, identical images kept together).")
    path = RES / "summary_test.csv"
    if path.exists():
        s = pd.read_csv(path)
        best = s.loc[s["f1_mean"].idxmax()]
        st.write(f"On the held-out test set, the best configuration of the study reached macro F1 "
                 f"**{best['f1_mean']:.3f}** and accuracy **{best['acc_mean']:.3f}**.")
    if path.exists():
        with st.expander("Research background: augmentation strategies compared during training"):
            names = {"none": "A0 none", "geometric": "A1 geometric", "color": "A2 photometric",
                     "noise_blur": "A3 noise+blur", "geometric_color": "A4 geometric+photometric",
                     "randaugment_erasing": "A5 RandAugment+erasing"}
            s["strategy"] = s["aug"].map(names)
            piv = s.pivot(index="strategy", columns="frac", values="f1_mean")
            piv.columns = [f"{c:.0%} of training data" for c in piv.columns]
            st.write("Test macro F1 by augmentation strategy and amount of training data (one run each):")
            st.dataframe(piv.round(3))
    st.caption(DISCLAIMER)


PAGES = {"Classify a leaf": page_classify, "Disease guide": page_guide, "About": page_about}
choice = st.sidebar.radio("Navigate", list(PAGES))
with st.sidebar.expander("System check"):
    for name, ok, info in status_rows():
        st.write(("OK  " if ok else "MISSING  ") + f"{name}: {info}")
PAGES[choice]()
