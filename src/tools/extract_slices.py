"""Axial slice extraction tool for MSVR (CT + labelmask overlay)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage

logger = logging.getLogger(__name__)

LABEL_BACKGROUND = 0
LABEL_LUNG = 1
LABEL_CYST = 2
LABEL_NODULE = 3

LABEL_NAMES = {
    LABEL_BACKGROUND: "Background",
    LABEL_LUNG: "Lung",
    LABEL_CYST: "Cyst",
    LABEL_NODULE: "Nodule",
}

COLORS_RGBA = {
    LABEL_BACKGROUND: (0.0, 0.0, 0.0, 0.0),
    LABEL_LUNG: (0.0, 1.0, 0.0, 0.15),
    LABEL_CYST: (1.0, 0.0, 0.0, 0.5),
    LABEL_NODULE: (1.0, 1.0, 0.0, 0.5),
}


def get_slice_aspect_ratio(spacing: Tuple[float, float, float], axis: Literal["axial", "sagittal", "coronal"]) -> float:
    sx, sy, sz = spacing
    if axis == "axial":
        return sy / sx
    if axis == "sagittal":
        return sz / sy
    if axis == "coronal":
        return sz / sx
    return 1.0


def load_ct_and_labelmap(ct_path: str, labelmap_path: str) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    logger.info("Loading CT: %s", ct_path)
    ct_nii = nib.load(ct_path)
    ct_data = ct_nii.get_fdata()

    logger.info("Loading Labelmap: %s", labelmap_path)
    labelmap_nii = nib.load(labelmap_path)
    labelmap_data = labelmap_nii.get_fdata().astype(np.uint8)

    spacing = tuple(ct_nii.header.get_zooms()[:3])
    if ct_data.shape != labelmap_data.shape:
        logger.warning("Shape mismatch: CT %s vs Labelmap %s", ct_data.shape, labelmap_data.shape)

    return ct_data, labelmap_data, spacing


def find_key_slice(
    labelmap_data: np.ndarray,
    criterion: Literal["max_cyst_area", "max_nodule_count", "max_lung_area"],
    axis: Literal["axial", "sagittal", "coronal"],
) -> int:
    axis_map = {"axial": 2, "sagittal": 0, "coronal": 1}
    ax = axis_map[axis]

    n_slices = labelmap_data.shape[ax]
    scores = np.zeros(n_slices)

    for i in range(n_slices):
        if ax == 0:
            slice_data = labelmap_data[i, :, :]
        elif ax == 1:
            slice_data = labelmap_data[:, i, :]
        else:
            slice_data = labelmap_data[:, :, i]

        if criterion == "max_cyst_area":
            scores[i] = np.sum(slice_data == LABEL_CYST)
        elif criterion == "max_nodule_count":
            nodule_mask = (slice_data == LABEL_NODULE).astype(np.uint8)
            if np.sum(nodule_mask) > 0:
                _labeled, num_features = ndimage.label(nodule_mask, structure=np.ones((3, 3)))
                scores[i] = num_features
            else:
                scores[i] = 0
        elif criterion == "max_lung_area":
            scores[i] = np.sum(slice_data == LABEL_LUNG)

    return int(np.argmax(scores))


def get_slice_data(data: np.ndarray, slice_idx: int, axis: Literal["axial", "sagittal", "coronal"]) -> np.ndarray:
    axis_map = {"axial": 2, "sagittal": 0, "coronal": 1}
    ax = axis_map[axis]

    if ax == 0:
        return data[slice_idx, :, :]
    if ax == 1:
        return data[:, slice_idx, :]
    return data[:, :, slice_idx]


def normalize_ct_window(ct_slice: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    low = window_center - window_width / 2
    high = window_center + window_width / 2
    clipped = np.clip(ct_slice, low, high)
    return (clipped - low) / (high - low + 1e-6)


def create_overlay_image(
    ct_slice: np.ndarray,
    labelmap_slice: np.ndarray,
    figsize: Tuple[int, int] = (10, 10),
    dpi: int = 100,
    show_legend: bool = True,
    title: str | None = None,
    aspect_ratio: float = 1.0,
):
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(ct_slice.T, cmap="gray", origin="lower", aspect=aspect_ratio)

    overlay = np.zeros((*labelmap_slice.shape, 4))
    for label, color in COLORS_RGBA.items():
        if label == LABEL_BACKGROUND:
            continue
        mask = labelmap_slice == label
        if np.any(mask):
            overlay[mask] = color

    ax.imshow(overlay.transpose(1, 0, 2), origin="lower", aspect=aspect_ratio)
    ax.axis("off")

    if show_legend:
        legend_patches = []
        for label, color in COLORS_RGBA.items():
            if label == LABEL_BACKGROUND:
                continue
            if np.any(labelmap_slice == label):
                patch = mpatches.Patch(color=color[:3], label=LABEL_NAMES[label], alpha=0.7)
                legend_patches.append(patch)
        if legend_patches:
            ax.legend(handles=legend_patches, loc="upper right", fontsize=8, framealpha=0.7)

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    return fig


def extract_key_slice(
    ct_path: str,
    labelmap_path: str,
    criterion: Literal["max_cyst_area", "max_nodule_count", "max_lung_area"],
    axis: Literal["axial", "sagittal", "coronal"],
    output_path: str,
    window_center: float = -600,
    window_width: float = 1500,
    figsize: Tuple[int, int] = (10, 10),
    dpi: int = 100,
) -> Dict[str, Any]:
    result = {
        "success": False,
        "output_path": str(output_path),
        "criterion": criterion,
        "axis": axis,
    }

    try:
        ct_data, labelmap_data, spacing = load_ct_and_labelmap(ct_path, labelmap_path)
        slice_idx = find_key_slice(labelmap_data, criterion, axis)
        result["slice_index"] = slice_idx

        ct_slice = get_slice_data(ct_data, slice_idx, axis)
        labelmap_slice = get_slice_data(labelmap_data, slice_idx, axis)

        ct_slice_norm = normalize_ct_window(ct_slice, window_center, window_width)
        title = f"{axis.capitalize()} View - Slice {slice_idx} ({criterion})"
        fig = create_overlay_image(ct_slice_norm, labelmap_slice, figsize=figsize, dpi=dpi, show_legend=True, title=title)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

        result["success"] = True
        logger.info("Saved slice image to: %s", output_path)
    except Exception as e:
        result["error"] = str(e)
        logger.error("Failed to extract slice: %s", e)

    return result


def extract_axial_slice(
    ct_path: str,
    labelmap_path: str,
    slice_index: int,
    output_path: str,
    window_center: float = -600,
    window_width: float = 1500,
    figsize: Tuple[int, int] = (10, 10),
    dpi: int = 100,
) -> Dict[str, Any]:
    result = {
        "success": False,
        "output_path": str(output_path),
        "slice_index": slice_index,
        "total_slices": 0,
        "cyst_area": 0,
        "nodule_count": 0,
    }

    try:
        ct_data, labelmap_data, spacing = load_ct_and_labelmap(ct_path, labelmap_path)
        total_slices = labelmap_data.shape[2]
        result["total_slices"] = total_slices

        if slice_index < 0 or slice_index >= total_slices:
            result["error"] = f"Slice index out of range: {slice_index}, valid 0-{total_slices - 1}"
            return result

        ct_slice = ct_data[:, :, slice_index]
        labelmap_slice = labelmap_data[:, :, slice_index]

        cyst_area = int(np.sum(labelmap_slice == LABEL_CYST))
        result["cyst_area"] = cyst_area

        nodule_mask = (labelmap_slice == LABEL_NODULE).astype(np.uint8)
        if np.sum(nodule_mask) > 0:
            _labeled, num_features = ndimage.label(nodule_mask, structure=np.ones((3, 3)))
            result["nodule_count"] = num_features
        else:
            result["nodule_count"] = 0

        ct_slice_norm = normalize_ct_window(ct_slice, window_center, window_width)
        aspect = get_slice_aspect_ratio(spacing, "axial")
        title = f"Axial Slice #{slice_index} / {total_slices - 1}"
        fig = create_overlay_image(
            ct_slice_norm,
            labelmap_slice,
            figsize=figsize,
            dpi=dpi,
            show_legend=True,
            title=title,
            aspect_ratio=aspect,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

        result["success"] = True
        logger.info("Saved axial slice image to: %s", output_path)
    except Exception as e:
        result["error"] = str(e)
        logger.error("Failed to extract axial slice: %s", e)

    return result


from .base import ToolContext, ToolResult, register_tool  # noqa: E402


def extract_key_slices_func(slice_index: int, context: ToolContext) -> ToolResult:
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"slice_axial_{slice_index}.png"

    result = extract_axial_slice(
        ct_path=context.ct_path,
        labelmap_path=context.labelmap_path,
        slice_index=slice_index,
        output_path=str(output_path),
    )

    if result.get("success"):
        total_slices = result.get("total_slices", 0)
        cyst_area = result.get("cyst_area", 0)
        nodule_count = result.get("nodule_count", 0)

        description = (
            f"2D axial slice generated - index: {slice_index}\n"
            f"Slice range: 0 - {total_slices - 1} (total {total_slices})\n"
            "Slice statistics:\n"
            f"  - Cyst area: {cyst_area} voxels\n"
            f"  - Nodule count: {nodule_count}\n"
            "Red=cyst, Yellow=nodule, Green=lung overlay."
        )
        return ToolResult(
            text=description,
            image_paths=[str(output_path)],
            success=True,
            metadata={
                "slice_index": slice_index,
                "total_slices": total_slices,
                "cyst_area": cyst_area,
                "nodule_count": nodule_count,
            },
        )

    return ToolResult(text=f"Slice extraction failed: {result.get('error', 'unknown error')}", success=False)


register_tool(
    name="extract_key_slices",
    description=(
        "Extract a specified axial slice and overlay the labelmask. "
        "Use with render_3d_view to inspect local morphology."
    ),
    parameters={
        "type": "object",
        "properties": {
            "slice_index": {
                "type": "integer",
                "description": "Axial slice index (0-based)",
            }
        },
        "required": ["slice_index"],
    },
    func=extract_key_slices_func,
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="2D Axial Slice Extraction Tool")
    parser.add_argument("-c", "--ct", required=True, help="CT NIfTI path")
    parser.add_argument("-l", "--labelmap", required=True, help="Labelmap NIfTI path")
    parser.add_argument("-o", "--output", required=True, help="Output image path")
    parser.add_argument("-s", "--slice", type=int, required=True, help="Axial slice index (0-based)")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    res = extract_axial_slice(
        ct_path=args.ct,
        labelmap_path=args.labelmap,
        slice_index=args.slice,
        output_path=args.output,
    )

    if res.get("success"):
        print(f"Generated axial slice: {args.output}")
        print(f"Slice index: {res.get('slice_index')}")
        print(f"Cyst area: {res.get('cyst_area')} voxels")
        print(f"Nodule count: {res.get('nodule_count')}")
    else:
        print(f"Failed: {res.get('error')}")
