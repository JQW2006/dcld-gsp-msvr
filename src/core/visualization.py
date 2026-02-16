"""Rendering and slice extraction abstractions for GSP+MSVR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

import numpy as np
from PIL import Image, ImageDraw

from ..tools import render_3d_coronal_with_axis
from ..tools.extract_slices import extract_axial_slice
from .labelmap import load_labelmap


@dataclass
class GSPResult:
    image_path: str
    total_slices: int
    metadata: dict


@dataclass
class SliceEvidence:
    slice_index: int
    image_path: str
    cyst_area: int
    nodule_count: int


@dataclass
class SliceExtractionResult:
    evidences: List[SliceEvidence]
    texts: List[str]


class GSPRenderer(Protocol):
    def render(self, labelmap_path: str, output_dir: str) -> GSPResult:
        ...


class SliceExtractor(Protocol):
    def extract(self, ct_path: str, labelmap_path: str, slice_indices: List[int], output_dir: str) -> SliceExtractionResult:
        ...


class DefaultGSPRenderer:
    def __init__(self, target_structure: str = "all"):
        self.target_structure = target_structure

    def render(self, labelmap_path: str, output_dir: str) -> GSPResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"3d_coronal_{self.target_structure}.png"

        result = render_3d_coronal_with_axis(
            labelmap_path=labelmap_path,
            output_path=str(output_path),
            target_structure=self.target_structure,
        )
        if not result.get("success"):
            raise RuntimeError(result.get("error", "3D rendering failed"))
        total_slices = int(result.get("total_axial_slices", 0))
        return GSPResult(
            image_path=str(output_path),
            total_slices=total_slices,
            metadata=result,
        )


class DefaultSliceExtractor:
    def extract(self, ct_path: str, labelmap_path: str, slice_indices: List[int], output_dir: str) -> SliceExtractionResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        evidences: List[SliceEvidence] = []
        texts: List[str] = []
        for idx in slice_indices:
            output_path = output_dir / f"slice_axial_{idx}.png"
            result = extract_axial_slice(
                ct_path=ct_path,
                labelmap_path=labelmap_path,
                slice_index=idx,
                output_path=str(output_path),
            )
            if not result.get("success"):
                texts.append(f"Slice extraction failed: idx={idx}, err={result.get('error', 'unknown error')}")
                continue
            total_slices = result.get("total_slices", 0)
            cyst_area = int(result.get("cyst_area", 0))
            nodule_count = int(result.get("nodule_count", 0))
            texts.append(
                "\n".join(
                    [
                        f"2D axial slice generated - index: {idx}",
                        f"Slice range: 0 - {total_slices - 1} (total {total_slices})",
                        "Slice statistics:",
                        f"  - Cyst area: {cyst_area} voxels",
                        f"  - Nodule count: {nodule_count}",
                        "Red=cyst, Yellow=nodule, Green=lung overlay.",
                    ]
                )
            )
            evidences.append(
                SliceEvidence(
                    slice_index=idx,
                    image_path=str(output_path),
                    cyst_area=cyst_area,
                    nodule_count=nodule_count,
                )
            )
        return SliceExtractionResult(evidences=evidences, texts=texts)


class MockGSPRenderer:
    """Lightweight renderer for tests (no PyVista dependency)."""

    def render(self, labelmap_path: str, output_dir: str) -> GSPResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "mock_gsp.png"
        labelmap = load_labelmap(Path(labelmap_path))
        total_slices = int(labelmap.data.shape[2])

        img = Image.new("RGB", (256, 256), color=(30, 30, 30))
        draw = ImageDraw.Draw(img)
        draw.text((10, 10), f"Mock GSP\nSlices={total_slices}", fill=(200, 200, 200))
        img.save(output_path)
        return GSPResult(
            image_path=str(output_path),
            total_slices=total_slices,
            metadata={"mock": True, "total_axial_slices": total_slices},
        )


class MockSliceExtractor:
    """Lightweight slice extractor for tests (no matplotlib dependency)."""

    def extract(self, ct_path: str, labelmap_path: str, slice_indices: List[int], output_dir: str) -> SliceExtractionResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        labelmap = load_labelmap(Path(labelmap_path))
        total_slices = int(labelmap.data.shape[2])

        evidences: List[SliceEvidence] = []
        texts: List[str] = []
        for idx in slice_indices:
            output_path = output_dir / f"mock_slice_{idx}.png"
            img = Image.new("RGB", (256, 256), color=(10, 10, 10))
            draw = ImageDraw.Draw(img)
            draw.text((10, 10), f"Slice {idx}", fill=(220, 220, 220))
            img.save(output_path)
            texts.append(
                "\n".join(
                    [
                        f"2D axial slice generated - index: {idx}",
                        f"Slice range: 0 - {total_slices - 1} (total {total_slices})",
                        "Slice statistics:",
                        "  - Cyst area: 0 voxels",
                        "  - Nodule count: 0",
                        "Red=cyst, Yellow=nodule, Green=lung overlay.",
                    ]
                )
            )
            evidences.append(SliceEvidence(slice_index=idx, image_path=str(output_path), cyst_area=0, nodule_count=0))
        return SliceExtractionResult(evidences=evidences, texts=texts)
