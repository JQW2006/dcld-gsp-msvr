"""Segmentation providers for the DCLD GSP+MSVR pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from .dataset import CaseMeta
from .labelmap import LabelmapBundle, derive_masks, fuse_masks, load_labelmap


@dataclass
class SegmentationResult:
    labelmap: LabelmapBundle
    lung_mask: np.ndarray
    cyst_mask: np.ndarray
    nodule_mask: Optional[np.ndarray]


class SegmentationProvider(Protocol):
    def segment(self, case: CaseMeta) -> SegmentationResult:
        ...


class PrecomputedLabelmapProvider:
    """Load precomputed labelmap from disk and derive lung/cyst masks."""

    def segment(self, case: CaseMeta) -> SegmentationResult:
        labelmap = load_labelmap(case.labelmask_path)
        lung_mask, cyst_mask, nodule_mask = derive_masks(labelmap.data)
        return SegmentationResult(
            labelmap=labelmap,
            lung_mask=lung_mask,
            cyst_mask=cyst_mask,
            nodule_mask=nodule_mask,
        )


def build_fused_labelmap(seg: SegmentationResult) -> LabelmapBundle:
    fused = fuse_masks(seg.lung_mask, seg.cyst_mask, seg.nodule_mask)
    return LabelmapBundle(
        data=fused,
        affine=seg.labelmap.affine,
        header=seg.labelmap.header,
        path=seg.labelmap.path,
    )
