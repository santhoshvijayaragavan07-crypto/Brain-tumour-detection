#!/usr/bin/env python3
"""Train MobileNetV2 (frozen base) on the 4-class brain MRI set; write metrics.json + Grad-CAM samples.

The folder layout is discovered from the extracted archive rather than assumed: any directory whose
name maps to glioma / meningioma / pituitary / notumor counts as a class folder, and an ancestor named
train/test/valid decides the split. Class index order is fixed to match class_names.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

CLASS_ALIASES = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "notumor": "no_tumor",
    "no_tumor": "no_tumor",
    "no-tumour": "no_tumor",
    "notumour": "no_tumor",
    "no tumour": "no_tumor",
    "no tumor": "no_tumor",
}
CLASS_ORDER = ["glioma", "meningioma", "no_tumor", "pituitary"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def discover(root: Path):
    """Return {'train': {class: [paths]}, 'test': {...}} by walking the tree."""
    found = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        cls = CLASS_ALIASES.get(p.name.strip().lower())
        if cls is None:
            continue
        imgs = [str(p / f) for f in filenames if Path(f).suffix.lower() in IMG_EXTS]
        if not imgs:
            continue
        split = None
        for parent in p.parents:
            name = parent.name.strip().lower()
            if name in ("test", "testing"):
                split = "test"
                break
            if name in ("train", "training"):
                split = "train"
                break
            if name in ("valid", "validation", "val"):
                split = "val"
                break
        split = split or "train"
        found.setdefault(split, {}).setdefault(cls, []).extend(imgs)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    tf.keras.utils.set_random_seed(42)

    root = Path(args.data_root) if args.data_root else None
    if root is None:
        for cand in Path("/tmp/dataset").rglob("*"):
            if cand.is_dir() and cand.name.strip().lower() in CLASS_ALIASES:
                root = cand.parent.parent if cand.parent.name.lower() in ("train", "training", "test", "testing") else cand.parent
                break
    if root is None or not root.exists():
        sys.exit("could not locate the extracted dataset root")

    found = discover(root)
    print("dataset root:", root, flush=True)
    for split in sorted(found):
        counts = {c: len(found[split].get(c, [])) for c in CLASS_ORDER}
        print(f"{split} counts: {counts} total={sum(counts.values())}", flush=True)

    train = found.get("train", {})
    test = found.get("test", {}) or found.get("val", {})
    if not train or not test:
        sys.exit(f"missing splits: train={list(train)} test={list(test)}")
    missing = [c for c in CLASS_ORDER if not train.get(c)]
    if missing:
        sys.exit(f"missing classes in train: {missing}")

    def make_ds(paths, labels, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle:
            ds = ds.shuffle(min(len(paths), 4000), seed=42, reshuffle_each_iteration=True)

        def load(path, label):
            img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            img = tf.image.resize(img, (args.img, args.img))
            img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
            return img, label

        return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch).prefetch(tf.data.AUTOTUNE)

    from sklearn.model_selection import train_test_split

    all_paths, all_labels = [], []
    for idx, cls in enumerate(CLASS_ORDER):
        for p in train[cls]:
            all_paths.append(p)
            all_labels.append(idx)
    # 90/10 split of the official Train folder for fitting and early stopping; the official Test
    # folder stays untouched until the final evaluation, matching the project's own protocol.
    tr_paths, va_paths, tr_labels, va_labels = train_test_split(
        all_paths, all_labels, test_size=0.10, random_state=42, stratify=all_labels)
    te_paths, te_labels = [], []
    for idx, cls in enumerate(CLASS_ORDER):
        for p in test.get(cls, []):
            te_paths.append(p)
            te_labels.append(idx)
    print(f"fit={len(tr_paths)} val={len(va_paths)} test={len(te_paths)}", flush=True)

    tr_ds = make_ds(tr_paths, tr_labels, True)
    va_ds = make_ds(va_paths, va_labels, False)
    te_ds = make_ds(te_paths, te_labels, False)

    base = tf.keras.applications.MobileNetV2(input_shape=(args.img, args.img, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(args.img, args.img, 3))
    conv_out = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(conv_out)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_ORDER), activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs)
    # same graph, with the last convolution activation exposed for Grad-CAM
    grad_model = tf.keras.Model(inputs, [conv_out, outputs])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary(print_fn=lambda s, **kw: print(s, flush=True))

    ckpt = str(Path(args.out) / "mobilenetv2_trained.keras")
    hist = model.fit(
        tr_ds, validation_data=va_ds, epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
        ],
        verbose=2,
    )
    model.save(ckpt)

    probs = model.predict(te_ds, verbose=0)
    pred = probs.argmax(1)
    acc = float((pred == np.array(te_labels)).mean())
    report = classification_report(te_labels, pred, target_names=CLASS_ORDER, output_dict=True, zero_division=0)
    cm = confusion_matrix(te_labels, pred).tolist()
    metrics = {
        "accuracy": acc,
        "classes": CLASS_ORDER,
        "confusion_matrix": cm,
        "per_class": {k: report[k] for k in CLASS_ORDER},
        "macro_f1": report["macro avg"]["f1-score"],
        "test_images": len(te_labels),
        "train_images": len(tr_labels),
        "epochs_run": len(hist.history.get("loss", [])),
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
    }
    Path(args.out, "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1", "test_images", "train_images", "epochs_run")}, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = 0
    for idx, cls in enumerate(CLASS_ORDER):
        hits = [p for p, l, pr in zip(te_paths, te_labels, pred) if l == idx and pr == idx]
        if not hits:
            continue
        raw = tf.io.decode_image(tf.io.read_file(hits[0]), channels=3, expand_animations=False)
        arr = tf.image.resize(raw, (args.img, args.img))
        x_in = tf.keras.applications.mobilenet_v2.preprocess_input(tf.expand_dims(arr, 0))
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x_in)
            score = preds[:, idx]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
        cam = tf.maximum(cam, 0) / (tf.reduce_max(cam) + 1e-8)
        cam = tf.image.resize(cam[..., None], (args.img, args.img))[..., 0].numpy()
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(arr.numpy().astype("uint8"))
        ax[0].set_title(f"input: {cls}")
        ax[0].axis("off")
        ax[1].imshow(arr.numpy().astype("uint8"))
        ax[1].imshow(cam, cmap="jet", alpha=0.45)
        ax[1].axis("off")
        ax[1].set_title(f"Grad-CAM: {cls}")
        fig.tight_layout()
        fig.savefig(str(Path(args.out) / f"gradcam_{cls}.png"), dpi=110)
        plt.close(fig)
        shown += 1
    print(f"wrote {shown} Grad-CAM samples", flush=True)


if __name__ == "__main__":
    main()
