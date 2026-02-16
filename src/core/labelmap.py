"""Labelmap utilities for DCLD GSP+MSVR pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np

LABEL_BACKGROUND = 0
LABEL_LUNG = 1
LABEL_CYST = 2
LABEL_NODULE = 3


@dataclass
class LabelmapBundle:
    data: np.ndarray
    affine: np.ndarray
    header: nib.Nifti1Header
    path: Path


def load_labelmap(path: Path) -> LabelmapBundle:
    nii = nib.load(str(path))
    data = nii.get_fdata().astype(np.uint8)
    return LabelmapBundle(data=data, affine=nii.affine, header=nii.header, path=path)


def derive_masks(labelmap: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    lung_mask = labelmap == LABEL_LUNG
    cyst_mask = labelmap == LABEL_CYST
    nodule_mask = labelmap == LABEL_NODULE if np.any(labelmap == LABEL_NODULE) else None
    return lung_mask, cyst_mask, nodule_mask


def fuse_masks(
    lung_mask: np.ndarray,
    cyst_mask: np.ndarray,
    nodule_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fuse binary masks into a single labelmap.

    Priority: nodule > cyst > lung > background.
    """
    labelmap = np.zeros(lung_mask.shape, dtype=np.uint8)
    labelmap[lung_mask] = LABEL_LUNG
    labelmap[cyst_mask] = LABEL_CYST
    if nodule_mask is not None:
        labelmap[nodule_mask] = LABEL_NODULE
    return labelmap


def save_labelmap(bundle: LabelmapBundle, output_path: Path) -> LabelmapBundle:
    output_path = Path(output_path)
    nii = nib.Nifti1Image(bundle.data.astype(np.uint8), bundle.affine, bundle.header)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nii, str(output_path))
    return LabelmapBundle(data=bundle.data, affine=bundle.affine, header=bundle.header, path=output_path)
