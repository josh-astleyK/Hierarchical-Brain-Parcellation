"""Hierarchical whole-brain parcellation, pathology segmentation and uncertainty score for a T1-weighted MRI."""
import argparse

import torch

from hierparc.pipeline import load_model, parcellate, preprocess, save


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True, help="T1-weighted MRI (NIfTI)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    model, temperature = load_model(device)
    volume, affine = preprocess(args.image)
    labels, pathology, report, table = parcellate(model, temperature, volume, device)
    save(args.out, args.image, labels, pathology, affine, report, table)
    print(report)


if __name__ == "__main__":
    main()
