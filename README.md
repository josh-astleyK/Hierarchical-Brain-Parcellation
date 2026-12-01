# Hierarchical Brain Parcellation

Whole-brain MRI parcellation at four levels of detail, with pathology segmentation and a case-level uncertainty score. Code and trained models for *Pathology-Aware Hierarchical Whole-Brain Parcellation with Entropy-based Uncertainty* (MIDL 2027, under review). It extends the [UMamba parcellation models](https://github.com/josh-astleyK/Lightweight-Brain-Parcellation).

Input: a T1-weighted MRI (NIfTI). Output, from a single forward pass:

| Output | Content |
|---|---|
| L0 | laterality (3 classes) |
| L1 | compartment (6 classes) |
| L2 | region (32 classes) |
| L3 | label (134 classes, Neuromorphometrics protocol) |
| pathology | binary mask of resection cavities and tumours |
| uncertainty score | fraction of predicted L3 labels with unusually high entropy (see below) |

The released model (`models/hierarchical_umamba.pt`) is the cross-validation fold-3 model used for the holdout results in the paper.

## Requirements

- Python 3.9 to 3.11
- PyTorch 2.1 or later and MONAI 1.3 or later (developed with PyTorch 2.8.0, MONAI 1.5.1 and mamba-ssm 1.2.2)
- Windows, Linux or macOS on the CPU; a CUDA GPU is optional

`mamba-ssm` is **not** required. Without it the Mamba block runs as plain PyTorch on the CPU or GPU with the same weights. On a CUDA GPU, `pip install mamba-ssm==1.2.2` gives faster inference.

## Installation

```bash
conda env create -f environment.yml
conda activate hier-parc
```

or, in an existing environment, `pip install -r requirements.txt`.

## Weights

The model file (`models/hierarchical_umamba.pt`) is stored with Git LFS. After cloning, fetch it with:

```bash
git lfs pull
```

Or download `hierarchical_umamba.pt` from the [Releases](../../releases) page and place it in `models/`.

## Usage

```bash
python infer.py --image t1.nii.gz --out results/
```

Options: `--device auto|cpu|cuda`, `--threads N`.

The image can be in any orientation and resolution. The outputs are saved on the grid of the input image.

## Output

| File | Content |
|---|---|
| `L0.nii.gz` ... `L3.nii.gz` | label maps |
| `pathology.nii.gz` | binary pathology mask |
| `report.json` | pathology detected, pathology volume (mL), uncertainty score |
| `label_uncertainty.csv` | one row per predicted L3 label: interior mean entropy, normal reference (mean, SD), z-score and whether the label is flagged as uncertain (z > 2) |

Example `report.json`:

```json
{
  "pathology_detected": true,
  "pathology_volume_ml": 127.47,
  "uncertainty_score": 0.0833
}
```

The label hierarchy (which L2, L1 and L0 class each L3 label belongs to) is in `resources/label_hierarchy.csv`.

## Uncertainty score

For each predicted L3 label, the mean normalised entropy of the model output is compared with the same label in radiologically normal cases (`resources/entropy_reference.csv`). The score is the fraction of predicted labels more than 2 standard deviations above normal. `label_uncertainty.csv` gives the same comparison for every predicted label, so that individual uncertain labels can be identified. It is higher when the anatomy is more disrupted, for example by a large tumour or resection, and indicates that the labels in that case are less reliable.

## Intended use

Research use only. This software is not a medical device and has not been clinically validated.

## Citation

Citation details will be added when the paper is published.

## Licence

- **Code:** Apache License 2.0 ([LICENSE](LICENSE)).
- **Trained model weights** (`models/hierarchical_umamba.pt`) and the uncertainty reference values: **CC BY-NC-SA 4.0**, non-commercial use only ([LICENSE-WEIGHTS.md](LICENSE-WEIGHTS.md)). One of the training datasets, EPISURG, is released under CC BY-NC-SA 4.0.

## Training data

The model was trained on pre-operative T1-weighted MRI from an internal epilepsy cohort (National Hospital for Neurology and Neurosurgery, London; UCL/UCLH REC 20/LO/0966 and the IDEAS database, REC 22/SC/0016), EPISURG (Pérez-García et al., 2020), the UPenn-GBM cohort (Bakas et al., 2022; CC BY 4.0) and the Amsterdam Open MRI Collection (Snoek et al., 2021), with additional SynthSeg-generated images. The internal data are not distributed. See the paper for details.

## Acknowledgements

The network builds on [U-Mamba](https://github.com/bowang-lab/U-Mamba) (Ma, Li and Wang, 2024), [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) and [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures) (DKFZ), and [Mamba](https://github.com/state-spaces/mamba) (Gu and Dao, 2023), all Apache-2.0; see [NOTICE](NOTICE). Pre- and post-processing use [MONAI](https://github.com/Project-MONAI/MONAI).
