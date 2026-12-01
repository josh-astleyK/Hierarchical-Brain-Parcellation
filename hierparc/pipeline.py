"""Pre-processing, sliding-window inference, post-processing and uncertainty score."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from scipy import ndimage as ndi

from .model import HEADS, PATCH, HierUMamba

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ("l0", "l1", "l2", "l3")
N_L3 = 134


def load_model(device):
    try:
        import mamba_ssm  # noqa: F401
        fast = device.type == "cuda"
    except ImportError:
        fast = False
    ckpt = torch.load(ROOT / "models" / "hierarchical_umamba.pt", map_location="cpu")
    model = HierUMamba(fast_mamba=fast)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["temperature_l3"]


def preprocess(path):
    """RAS orientation, 1 mm isotropic resampling, intensity scaling to [0, 1] (0.5th-99.5th percentile)."""
    from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd,
                                  ScaleIntensityRangePercentilesd, Spacingd)
    tf = Compose([
        LoadImaged(keys="image", image_only=False), EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"), Spacingd(keys="image", pixdim=(1, 1, 1), mode="bilinear"),
        ScaleIntensityRangePercentilesd(keys="image", lower=0.5, upper=99.5, b_min=0, b_max=1, clip=True),
        EnsureTyped(keys="image"),
    ])
    img = tf({"image": str(path)})["image"]
    return img.as_tensor().unsqueeze(0), np.asarray(img.affine, dtype=float)


def forward(model, volume, device, overlap=0.5):
    """Logits of all heads, concatenated along channels: (1, 3 + 6 + 32 + 134 + 2, D, H, W)."""
    with torch.no_grad():
        return sliding_window_inference(volume.to(device), PATCH, 1, lambda t: torch.cat(model(t), dim=1),
                                        overlap=overlap, mode="gaussian")


def split_heads(out):
    edges = np.cumsum([0] + [n for _, n in HEADS])
    return {name: out[:, a:b] for (name, _), a, b in zip(HEADS, edges[:-1], edges[1:])}


def largest_component(pred):
    binary = pred > 0
    lab, n = ndi.label(binary)
    if n <= 1:
        return pred.copy()
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    out = pred.copy()
    out[lab != sizes.argmax()] = 0
    return out


def clean_labels(pred, n_classes):
    """Largest foreground component, then per-label largest component with nearest-label fill."""
    pred = largest_component(pred)
    holes = np.zeros(pred.shape, bool)
    for c in range(1, n_classes):
        mask = pred == c
        if not mask.any():
            continue
        lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            holes |= mask & (lab != sizes.argmax())
    if holes.any():
        idx = ndi.distance_transform_edt(holes, return_distances=False, return_indices=True)
        pred = np.where(holes, pred[tuple(idx)], pred)
    return pred


def clean_pathology(mask, brain, min_voxels=500, min_brain_frac=0.5, dilate=2):
    """Remove components smaller than min_voxels or lying mostly outside the (dilated) brain."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask
    brain = ndi.binary_dilation(brain, ndi.generate_binary_structure(3, 1), iterations=dilate)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    inside = np.bincount(lab[brain & mask].ravel(), minlength=n + 1)
    keep = np.zeros(n + 1, bool)
    keep[1:] = (sizes[1:] >= min_voxels) & (inside[1:] / np.maximum(sizes[1:], 1) >= min_brain_frac)
    return keep[lab]


def label_entropy(logits_l3, labels, valid, temperature, interior_mm=2.0):
    """Mean normalised L3 entropy over the interior of each predicted label (more than 2 voxels from a label boundary)."""
    ent = np.zeros(labels.shape, np.float32)
    for s in range(0, labels.shape[0], 32):
        p = torch.softmax(logits_l3[:, :, s:s + 32] / temperature, dim=1)
        ent[s:s + 32] = (-(p * torch.log(p.clamp_min(1e-8))).sum(1) / np.log(N_L3))[0].numpy()
    boundary = np.zeros(labels.shape, bool)
    for ax in range(3):
        diff = np.diff(labels, axis=ax) != 0
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        boundary[tuple(lo)] |= diff
        boundary[tuple(hi)] |= diff
    interior = (ndi.distance_transform_edt(~boundary) > interior_mm) & valid
    lab = labels[interior].astype(np.int64)
    count = np.bincount(lab, minlength=N_L3)
    mean = np.bincount(lab, weights=ent[interior], minlength=N_L3) / np.maximum(count, 1)
    return mean, count > 0, count


def uncertainty_table(label_mean, present, count):
    """One row per predicted L3 label: interior mean entropy, the radiologically normal reference (mean, SD), z-score and the uncertain flag (z > 2)."""
    ref = np.genfromtxt(ROOT / "resources" / "entropy_reference.csv", delimiter=",", names=True)
    ref = {int(l): (m, s) for l, m, s in zip(ref["label"], ref["mean"], ref["sd"])}
    with open(ROOT / "resources" / "label_hierarchy.csv", newline="") as f:
        names = {int(r["label_id"]): (r["label"], r["l2"]) for r in csv.DictReader(f)}
    rows = []
    for k in range(1, N_L3):
        if not present[k]:
            continue
        z = (label_mean[k] - ref[k][0]) / ref[k][1] if k in ref else float("nan")
        rows.append({"label_id": k, "label": names[k][0], "l2_region": names[k][1], "interior_voxels": int(count[k]), "entropy_mean": round(float(label_mean[k]), 6),
                     "reference_mean": round(float(ref[k][0]), 6) if k in ref else "", "reference_sd": round(float(ref[k][1]), 6) if k in ref else "",
                     "z": round(float(z), 3) if k in ref else "", "uncertain": int(z > 2) if k in ref else ""})
    return rows


def uncertainty_score(label_mean, present):
    """Fraction of predicted L3 labels whose entropy is more than 2 SD above that in radiologically normal cases."""
    ref = np.genfromtxt(ROOT / "resources" / "entropy_reference.csv", delimiter=",", names=True)
    z = (label_mean[ref["label"].astype(int)] - ref["mean"]) / ref["sd"]
    ok = present[ref["label"].astype(int)]
    return float((z[ok] > 2).mean()) if ok.any() else float("nan")


def parcellate(model, temperature, volume, device, overlap=0.5):
    """Returns the post-processed label maps (L0-L3), pathology mask, report and per-label uncertainty table on the 1 mm RAS grid."""
    heads = split_heads(forward(model, volume, device, overlap))
    raw = {k: heads[k].argmax(1)[0].cpu().numpy().astype(np.int32) for k in LEVELS}
    prob = torch.softmax(heads["pathology"], dim=1)[0, 1].cpu().numpy()
    labels = {"l0": largest_component(raw["l0"])}
    labels.update({k: clean_labels(raw[k], dict(HEADS)[k]) for k in LEVELS[1:]})
    pathology = clean_pathology(prob > 0.5, labels["l1"] > 0)
    mean, present, count = label_entropy(heads["l3"].cpu(), raw["l3"], labels["l3"] > 0, temperature)
    score = uncertainty_score(mean, present)
    table = uncertainty_table(mean, present, count)
    report = {"pathology_detected": bool(pathology.any()), "pathology_volume_ml": round(float(pathology.sum()) / 1000, 2),
              "uncertainty_score": round(score, 4)}
    return labels, pathology, report, table


def to_input_grid(volume, affine_1mm, shape, affine):
    """Nearest-neighbour resampling of a label volume onto the input image grid."""
    m = np.linalg.inv(affine_1mm) @ affine
    return ndi.affine_transform(volume.astype(np.int16), m[:3, :3], offset=m[:3, 3], output_shape=shape, order=0)


def save(out_dir, image_path, labels, pathology, affine_1mm, report, table=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = nib.load(str(image_path))
    maps = {k.upper(): v for k, v in labels.items()}
    maps["pathology"] = pathology
    for name, vol in maps.items():
        arr = to_input_grid(vol, affine_1mm, ref.shape, ref.affine)
        nib.save(nib.Nifti1Image(arr.astype(np.uint8), ref.affine), str(out_dir / f"{name}.nii.gz"))
    json.dump(report, open(out_dir / "report.json", "w"), indent=2)
    if table:
        with open(out_dir / "label_uncertainty.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
