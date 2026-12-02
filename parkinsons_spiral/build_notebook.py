"""Rebuilds parkinsons_spiral_colab.ipynb. Run after editing this file or app/index.html:

    python build_notebook.py
"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
APP_HTML = (HERE / "app" / "index.html").read_text(encoding="utf-8")

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def raw(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


def code(text):
    src = text.strip("\n")
    ast.parse(src)  # fail the build on a syntax error
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src})


md("""
# Parkinson's Spiral Test

Trains a model that tells **healthy** spiral drawings from **Parkinson's** spiral drawings, measures it honestly with cross-validation, then opens a **live demo** where anyone can draw a spiral on a phone and get a result.

**How to use**

1. `Runtime > Change runtime type > T4 GPU` (optional, but faster).
2. In the **Settings** cell, pick where the data comes from (`kaggle`, `upload` or `path`).
3. `Runtime > Run all`. The last cell prints a public link: open it on a phone.

**Expected folder layout** (the Kaggle dataset `kmader/parkinsons-drawings` already looks like this):

```
spiral/
  training/
    healthy/     *.png
    parkinson/   *.png
  testing/
    healthy/
    parkinson/
```

> Research / demo project. The dataset is tiny (about 100 spirals), so this is **not** a medical device and must not be used to diagnose anyone.
""")

md("## 1. Settings")

code('''
# ---- Where does the data come from? ----
#   "kaggle" : download kmader/parkinsons-drawings automatically (no API key needed)
#   "upload" : you upload a .zip of the dataset from your computer
#   "path"   : the data is already in Colab / Google Drive, set DATA_PATH below
DATA_SOURCE = "kaggle"

KAGGLE_DATASET = "kmader/parkinsons-drawings"
DATA_PATH = "/content/drive/MyDrive/parkinsons-drawings"   # only used when DATA_SOURCE = "path"

DRAWING_TYPE = "spiral"      # "spiral" or "wave" (the Kaggle dataset has both)

# ---- Training settings ----
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS_HEAD = 15             # stage 1: train only the new classifier head
EPOCHS_FINETUNE = 10         # stage 2: also train the top of MobileNetV2
CV_FOLDS = 5                 # cross-validation folds
SEED = 42
''')

md("## 2. Imports")

code('''
import os
import random
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from tensorflow import keras
from tensorflow.keras import layers

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU") or "none (running on CPU)")
''')

md("## 3. Get the dataset")

code('''
if DATA_SOURCE == "kaggle":
    import kagglehub
    data_root = Path(kagglehub.dataset_download(KAGGLE_DATASET))

elif DATA_SOURCE == "upload":
    from google.colab import files
    uploaded = files.upload()                      # choose your dataset .zip
    data_root = Path("/content/dataset")
    data_root.mkdir(exist_ok=True)
    for name in uploaded:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(name) as z:
                z.extractall(data_root)
        else:
            print("Skipped (not a .zip):", name)

elif DATA_SOURCE == "path":
    if DATA_PATH.startswith("/content/drive"):
        from google.colab import drive
        drive.mount("/content/drive")
    data_root = Path(DATA_PATH)

else:
    raise ValueError('DATA_SOURCE must be "kaggle", "upload" or "path"')

assert data_root.exists(), f"Folder not found: {data_root}"
print("Dataset root:", data_root)
''')

code('''
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def images_in(folder):
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def class_folders(folder):
    """Sub-folders of `folder` that directly contain images."""
    return sorted(d.name for d in folder.iterdir() if d.is_dir() and images_in(d))


def find_split(root, drawing, split_names):
    """Find e.g. .../spiral/training (a folder holding healthy/ and parkinson/).
    Picks the shortest matching path, because the Kaggle zip contains a duplicate copy."""
    hits = []
    for dirpath, _, _ in os.walk(root):
        p = Path(dirpath)
        if (p.name.lower() in split_names
                and drawing in [part.lower() for part in p.parts]
                and len(class_folders(p)) >= 2):
            hits.append(p)
    return min(hits, key=lambda p: len(p.parts)) if hits else None


split_dirs = [d for d in (find_split(data_root, DRAWING_TYPE, {"training", "train"}),
                          find_split(data_root, DRAWING_TYPE, {"testing", "test"})) if d]
assert split_dirs, (
    f"Could not find a '{DRAWING_TYPE}/training' folder with class sub-folders inside {data_root}. "
    "Check the folder layout shown at the top of the notebook.")

class_names = class_folders(split_dirs[0])       # alphabetical: index 0 and index 1
assert len(class_names) == 2, f"Expected 2 classes, found {class_names}"

# Cross-validation makes its own splits, so the training and testing folders are pooled.
paths, labels = [], []
for d in split_dirs:
    for i, cls in enumerate(class_names):
        if (d / cls).is_dir():
            files_ = images_in(d / cls)
            paths += [str(f) for f in files_]
            labels += [i] * len(files_)
            print(f"{d.name}/{cls}: {len(files_)} images")
paths, labels = np.array(paths), np.array(labels)


def subject_id(path, label):
    """Files are named like V01HE02.png: V01 is the person. Drawings by the same person
    must stay in the same fold, otherwise the score is inflated."""
    m = re.match(r"(V\\d+)", Path(path).stem, flags=re.IGNORECASE)
    return f"{label}_{m.group(1).upper()}" if m else Path(path).stem


groups = np.array([subject_id(p, y) for p, y in zip(paths, labels)])
print(f"\\nTotal: {len(paths)} images, {len(set(groups))} people, classes = {class_names}")
print("The model outputs the probability of:", class_names[1])
''')

md("""
## 4. Image pipeline

Every image, whether a scan from the dataset or a finger drawing from the demo, goes through the same `to_model_input` step: resize and convert to grayscale, so ink colour and paper tint do not matter.
""")

code('''
def to_model_input(img):
    """HxWx3 image (0-255) -> IMG_SIZE x IMG_SIZE x 3 grayscale float image (0-255)."""
    img = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE))
    return tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(img))


def load_image(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    return to_model_input(img), tf.cast(label, tf.float32)[None]


def make_ds(idx, training):
    ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx]))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(idx), seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# Look at a few drawings
show = np.random.default_rng(SEED).choice(len(paths), size=min(8, len(paths)), replace=False)
plt.figure(figsize=(14, 4))
for k, i in enumerate(show):
    img, _ = load_image(paths[i], labels[i])
    plt.subplot(1, len(show), k + 1)
    plt.imshow(img.numpy().astype("uint8"))
    plt.title(class_names[labels[i]])
    plt.axis("off")
plt.show()
''')

md("""
## 5. The model

With so few images, a network trained from scratch would just memorise them. Instead we reuse MobileNetV2 (already trained on ImageNet) and add a small classifier on top. Random rotations / zooms / shifts create extra variety during training.
""")

code('''
def build_model():
    augment = keras.Sequential([
        layers.RandomRotation(0.08),               # about +/- 30 degrees
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.1),
    ], name="augment")

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")

    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # MobileNetV2 expects pixels in [-1, 1]
    x = base(x, training=False)                    # keep BatchNorm layers in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs), base


def train_model(train_idx, verbose=0):
    """Same recipe every time (fixed epochs, no peeking at held-out data)."""
    keras.backend.clear_session()
    model, base = build_model()
    ds = make_ds(train_idx, training=True)

    # Stage 1: only the new classifier head learns
    base.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.fit(ds, epochs=EPOCHS_HEAD, verbose=verbose)

    # Stage 2: fine-tune the last 30 layers of MobileNetV2 with a small learning rate
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="binary_crossentropy",
                  metrics=["accuracy"])
    model.fit(ds, epochs=EPOCHS_FINETUNE, verbose=verbose)
    return model
''')

md("""
## 6. Cross-validation: the accuracy number

The data is split into 5 parts. Five times, a fresh model trains on 4 parts and is tested on the part it never saw. Every image is tested exactly once, and all drawings by one person stay in the same part. The average is the number to report.
""")

code('''
cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
oof_prob = np.zeros(len(paths))            # out-of-fold prediction for every image
fold_acc, fold_auc = [], []

for fold, (tr, te) in enumerate(cv.split(paths, labels, groups), start=1):
    model = train_model(tr)
    oof_prob[te] = model.predict(make_ds(te, training=False), verbose=0).ravel()
    fold_acc.append(accuracy_score(labels[te], oof_prob[te] >= 0.5))
    fold_auc.append(roc_auc_score(labels[te], oof_prob[te]))
    print(f"Fold {fold}: tested on {len(te)} unseen images, "
          f"accuracy {fold_acc[-1]:.1%}, AUC {fold_auc[-1]:.3f}")

oof_pred = (oof_prob >= 0.5).astype(int)
print(f"\\nCross-validated accuracy: {np.mean(fold_acc):.1%} (+/- {np.std(fold_acc):.1%} between folds)")
print(f"Cross-validated ROC AUC:  {np.mean(fold_auc):.3f}\\n")
print(classification_report(labels, oof_pred, target_names=class_names))

ConfusionMatrixDisplay(confusion_matrix(labels, oof_pred), display_labels=class_names).plot(
    cmap="Blues", colorbar=False)
plt.title(f"All {len(paths)} images, each predicted by a model that never saw it")
plt.show()
''')

md("## 7. Final model\n\nTrained on every image with the same recipe. The cross-validation score above is the estimate of how good it is.")

code('''
model = train_model(np.arange(len(paths)), verbose=2)

MODEL_FILE = f"parkinsons_{DRAWING_TYPE}_model.keras"
model.save(MODEL_FILE)
print("Saved", MODEL_FILE)

# Uncomment to download it to your computer:
# from google.colab import files; files.download(MODEL_FILE)
''')

md("""
## 8. Live app: draw a spiral, get a report

The next cell writes the app's web page to `spiral_app.html`. The cell after it starts a small server that shows that page and connects it to the model trained above, then prints a public link. Open the link on a phone.

- **Draw on screen**: draw with a finger. The report adds timing, steadiness and shape measurements.
- **Photo of paper**: pen on paper, then a photo. Closest to what the model was trained on, so the model score is more reliable this way.

The link works for as long as this Colab session is running.
""")

raw("%%writefile spiral_app.html\n" + APP_HTML)

code('''
import io

try:
    import gradio as gr
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio"])
    import gradio as gr
from PIL import Image
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route


def parkinson_probability(rgb):
    p = float(model(to_model_input(rgb)[None], training=False)[0, 0])   # probability of class_names[1]
    return p if "park" in class_names[1].lower() else 1 - p


async def spiral_page(request):
    return HTMLResponse(Path("spiral_app.html").read_text(encoding="utf-8"))


async def spiral_info(request):
    return JSONResponse({"cv_accuracy": float(np.mean(fold_acc)), "n_images": int(len(paths))})


async def spiral_predict(request):
    img = Image.open(io.BytesIO(await request.body())).convert("RGB")
    return JSONResponse({"parkinson_probability": parkinson_probability(np.asarray(img))})


# Gradio is used only for its free public link; the page itself is spiral_app.html.
with gr.Blocks(title="Spiral Test") as demo:
    gr.Markdown("# Spiral Test\\nThe app lives at **/spiral**: add `/spiral` to the end of this page's address.")

app, local_url, share_url = demo.launch(share=True, prevent_thread_lock=True)
for route in (Route("/spiral", spiral_page),
              Route("/spiral/info", spiral_info),
              Route("/spiral/predict", spiral_predict, methods=["POST"])):
    app.router.routes.insert(0, route)

print("\\nOpen this on the phone:", (share_url or local_url).rstrip("/") + "/spiral")
''')

md("""
## 9. Ideas to add next

- **Collect phone drawings**: the model learned from pen-on-paper scans. Saving the spirals people draw in the demo (with consent) and retraining on them is the biggest improvement available.
- **Wave drawings**: set `DRAWING_TYPE = "wave"` and re-run, then combine both tests for one person.
- **Grad-CAM**: show a heatmap of which part of the spiral the model looked at.
- **Drawing dynamics**: on a phone you can also record speed, pauses and tremor frequency while the person draws, which paper scans cannot capture.
- **Classic baseline**: HOG features + Random Forest trains in seconds and is a good sanity check.
- **On-device app**: convert the model to TensorFlow Lite so it runs inside a phone app with no internet.
""")

nb = {
    "cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT = HERE / "parkinsons_spiral_colab.ipynb"
with open(OUT, "w") as f:
    json.dump(nb, f, indent=1)
    f.write("\n")
print("wrote", OUT, "with", len(cells), "cells")
