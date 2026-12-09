"""Repair a Keras 2.15 .keras file whose weights were saved with Windows-style
backslash paths and auto-generated layer names, then load it.

Used by app.py on Streamlit. Nothing is written to the repository: the repaired
copy goes to a temp file next to the original.
"""

import io
import json
import os
import zipfile

import h5py


_CLASS_TO_PREFIX = {
    "InputLayer": "input_layer",
    "Conv2D": "conv2d",
    "DepthwiseConv2D": "depthwise_conv2d",
    "BatchNormalization": "batch_normalization",
    "ReLU": "re_lu",
    "ZeroPadding2D": "zero_padding2d",
    "Add": "add",
    "Dense": "dense",
    "Dropout": "dropout",
    "GlobalAveragePooling2D": "global_average_pooling2d",
    "Rescaling": "rescaling",
    "Sequential": "sequential",
    "Functional": "functional",
}


def _auto_name(class_name):
    return _CLASS_TO_PREFIX.get(class_name)


def _match_by_type(cfg_layers, weight_names):
    """Pair config layers with weight group names by class and order."""
    mapping = {}
    used = set()
    for layer in cfg_layers:
        cls = layer.get("class_name")
        want = _auto_name(cls)
        if not want:
            continue
        candidates = [
            n for n in weight_names
            if n not in used and (n == want or n.startswith(want + "_"))
        ]
        if candidates:
            mapping[candidates[0]] = layer.get("config", {}).get("name")
            used.add(candidates[0])
    return mapping


def _copy_group(src, dst_parent, new_name, renames):
    """Copy one HDF5 group/dataset tree, renaming child groups via `renames`."""
    dst = dst_parent.create_group(new_name)
    for k, v in src.attrs.items():
        dst.attrs[k] = v
    for child in src:
        obj = src[child]
        target = renames.get(child, child)
        if isinstance(obj, h5py.Group):
            _copy_group(obj, dst, target, {})
        else:
            data = obj[()]
            dst.create_dataset(target, data=data)
    return dst


def repair_keras_file(src_path, dst_path=None):
    """Return a path to a loadable .keras copy of `src_path`."""
    if dst_path is None:
        dst_path = os.path.join(
            os.path.dirname(os.path.abspath(src_path)),
            "_repaired_" + os.path.basename(src_path),
        )

    with zipfile.ZipFile(src_path) as z:
        config = json.loads(z.read("config.json"))
        weights = z.read("model.weights.h5")
        metadata = z.read("metadata.json") if "metadata.json" in z.namelist() else None

    model_layers = config["config"]["layers"]

    # top level: pair the 9 model layers with the root weight groups
    with h5py.File(io.BytesIO(weights), "r") as src:
        root_names = list(src.keys())
        leaf_names = [n.split("\\")[-1] for n in root_names]
        top_map = _match_by_type(model_layers, leaf_names)

        # inside the MobileNetV2 functional, pair its 154 layers too
        func_cfg = next((l for l in model_layers if l.get("class_name") == "Functional"), None)
        inner_map = {}
        if func_cfg:
            func_leaf = next(
                (n for n, t in top_map.items() if t == func_cfg["config"].get("name")), None
            )
            func_group = next(
                (rn for rn in root_names if rn.split("\\")[-1] == func_leaf), None
            )
            if func_group:
                prefix = func_group + "\\layers\\"
                inner_names = [
                    rn.split("\\")[-1] for rn in root_names if rn.startswith(prefix)
                ]
                inner_map = _match_by_type(func_cfg["config"]["layers"], inner_names)

        out = io.BytesIO()
        func_name = (func_cfg or {}).get("config", {}).get("name")
        with h5py.File(out, "w") as dst:
            for name in root_names:
                obj = src[name]
                parts = [top_map.get(p, p) for p in name.split("\\")]
                parent = dst
                for part in parts[:-1]:
                    parent = parent.require_group(part)
                leaf = parts[-1]
                if parts[:-1] == ["layers", func_name, "layers"]:
                    leaf = inner_map.get(leaf, leaf)
                _copy_group(obj, parent, leaf, {})

    with zipfile.ZipFile(dst_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("config.json", json.dumps(config))
        if metadata is not None:
            z.writestr("metadata.json", metadata)
        z.writestr("model.weights.h5", out.getvalue())
    return dst_path
