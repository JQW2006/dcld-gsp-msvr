"""3D rendering tool for GSP (coronal view with axial index axis)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import measure

logger = logging.getLogger(__name__)

# PyVista configuration (off-screen rendering)
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_USE_IPYVTK"] = "false"
os.environ["VTK_USE_LEGACY_RENDERING"] = "1"

import pyvista as pv  # noqa: E402

pv.global_theme.allow_empty_mesh = True
pv.OFF_SCREEN = True
HAS_PYVISTA = True

if os.environ.get("DISPLAY") is None:
    logger.info("Headless environment detected, using off-screen rendering")

# Label definitions
LABEL_BACKGROUND = 0
LABEL_LUNG = 1
LABEL_CYST = 2
LABEL_NODULE = 3

COLORS = {
    "lung": "green",
    "cyst": "red",
    "nodule": "yellow",
}

AXIS_WIDTH = 80


def load_labelmap(labelmap_path: str) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    logger.info("Loading labelmap: %s", labelmap_path)
    nii = nib.load(labelmap_path)
    data = nii.get_fdata().astype(np.uint8)
    spacing = tuple(nii.header.get_zooms()[:3])
    logger.debug("Shape=%s, Spacing=%s", data.shape, spacing)
    return data, spacing


def extract_mesh(binary_mask: np.ndarray, spacing: Tuple[float, float, float], decimate_ratio: float = 0.5):
    if not HAS_PYVISTA:
        raise RuntimeError("PyVista is not installed")
    if np.sum(binary_mask) == 0:
        logger.warning("No voxels found in binary mask")
        return None

    try:
        verts, faces, _normals, _values = measure.marching_cubes(
            binary_mask, level=0.5, spacing=spacing
        )
        faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64)
        mesh = pv.PolyData(verts, faces_pv.flatten())
        try:
            n_faces = mesh.n_cells
        except Exception:
            n_faces = len(faces)
        if decimate_ratio < 1.0 and n_faces > 1000:
            mesh = mesh.decimate(decimate_ratio)
        return mesh
    except Exception as e:
        logger.error("Failed to extract mesh: %s", e)
        return None


def get_camera_position(view_type: str, bounds: list, center: list) -> Dict[str, Any]:
    max_range = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    distance = max_range * 2.5
    views = {
        "axial": {
            "position": (center[0], center[1], center[2] + distance),
            "focal_point": center,
            "up": (0, -1, 0),
        },
        "sagittal": {
            "position": (center[0] + distance, center[1], center[2]),
            "focal_point": center,
            "up": (0, 0, 1),
        },
        "coronal": {
            "position": (center[0], center[1] - distance, center[2]),
            "focal_point": center,
            "up": (0, 0, 1),
        },
    }
    return views.get(view_type, views["axial"])


def _add_slice_axis_to_image(
    render_img: np.ndarray,
    total_slices: int,
    spacing: Tuple[float, float, float],
    axis_width: int = 80,
    tick_interval: int = 50,
) -> Image.Image:
    del spacing

    pil_img = Image.fromarray(render_img)
    img_width, img_height = pil_img.size

    new_width = img_width + axis_width
    new_img = Image.new("RGB", (new_width, img_height), (255, 255, 255))
    new_img.paste(pil_img, (axis_width, 0))

    draw = ImageDraw.Draw(new_img)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 11)
        font_title = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_small = font
        font_title = font

    axis_x = axis_width - 15
    axis_top = 60
    axis_bottom = img_height - 60
    axis_length = axis_bottom - axis_top

    draw.line([(axis_x, axis_top), (axis_x, axis_bottom)], fill=(0, 0, 0), width=2)

    arrow_size = 8
    draw.polygon(
        [(axis_x, axis_top - arrow_size), (axis_x - arrow_size // 2, axis_top), (axis_x + arrow_size // 2, axis_top)],
        fill=(0, 0, 0),
    )

    if total_slices <= 100:
        tick_interval = 20
    elif total_slices <= 200:
        tick_interval = 25
    elif total_slices <= 400:
        tick_interval = 50
    else:
        tick_interval = 100

    for slice_idx in range(0, total_slices + 1, tick_interval):
        y_pos = axis_bottom - (slice_idx / total_slices) * axis_length
        tick_length = 8 if slice_idx % (tick_interval * 2) == 0 else 5
        draw.line([(axis_x - tick_length, y_pos), (axis_x, y_pos)], fill=(0, 0, 0), width=1)
        label = str(slice_idx)
        bbox = draw.textbbox((0, 0), label, font=font_small)
        text_width = bbox[2] - bbox[0]
        draw.text((axis_x - tick_length - text_width - 3, y_pos - 6), label, fill=(0, 0, 0), font=font_small)

    if total_slices % tick_interval != 0:
        y_pos = axis_top
        draw.line([(axis_x - 8, y_pos), (axis_x, y_pos)], fill=(0, 0, 0), width=1)
        label = str(total_slices - 1)
        bbox = draw.textbbox((0, 0), label, font=font_small)
        text_width = bbox[2] - bbox[0]
        draw.text((axis_x - 8 - text_width - 3, y_pos - 6), label, fill=(0, 0, 0), font=font_small)

    draw.text((5, axis_top - 35), "Axial", fill=(0, 0, 0), font=font_title)
    draw.text((5, axis_top - 20), "Slice", fill=(0, 0, 0), font=font_title)

    draw.text((5, axis_top + 5), "(Head)", fill=(100, 100, 100), font=font_small)
    draw.text((5, axis_bottom - 15), "(Feet)", fill=(100, 100, 100), font=font_small)

    legend_y = img_height - 45
    legend_x = axis_width + 10
    draw.rectangle([(legend_x, legend_y), (legend_x + 15, legend_y + 15)], fill=(255, 0, 0))
    draw.text((legend_x + 20, legend_y), "Cyst", fill=(0, 0, 0), font=font_small)

    draw.rectangle([(legend_x + 70, legend_y), (legend_x + 85, legend_y + 15)], fill=(255, 255, 0))
    draw.text((legend_x + 90, legend_y), "Nodule", fill=(0, 0, 0), font=font_small)

    draw.rectangle([(legend_x + 160, legend_y), (legend_x + 175, legend_y + 15)], outline=(0, 128, 0), width=2)
    draw.text((legend_x + 180, legend_y), "Lung", fill=(0, 0, 0), font=font_small)

    return new_img


def render_3d_coronal_with_axis(
    labelmap_path: str,
    output_path: str,
    target_structure: Literal["cyst", "nodule", "all"] = "all",
    lung_opacity: float = 0.15,
    window_size: Tuple[int, int] = (1024, 1024),
    decimate_ratio: float = 0.5,
) -> Dict[str, Any]:
    if not HAS_PYVISTA:
        return {"success": False, "error": "PyVista is not installed"}

    result = {
        "success": False,
        "output_path": str(output_path),
        "target_structure": target_structure,
        "total_axial_slices": 0,
    }

    try:
        data, spacing = load_labelmap(labelmap_path)
        total_axial_slices = data.shape[2]
        result["total_axial_slices"] = total_axial_slices

        lung_mask = (data == LABEL_LUNG).astype(np.uint8)
        cyst_mask = (data == LABEL_CYST).astype(np.uint8)
        nodule_mask = (data == LABEL_NODULE).astype(np.uint8)

        logger.info("Extracting meshes...")
        lung_mesh = extract_mesh(lung_mask, spacing, decimate_ratio)
        cyst_mesh = extract_mesh(cyst_mask, spacing, decimate_ratio) if target_structure in ["cyst", "all"] else None
        nodule_mesh = (
            extract_mesh(nodule_mask, spacing, decimate_ratio) if target_structure in ["nodule", "all"] else None
        )

        if lung_mesh is None and cyst_mesh is None and nodule_mesh is None:
            result["error"] = "No valid mesh data found"
            return result

        bounds = None
        for mesh in [lung_mesh, cyst_mesh, nodule_mesh]:
            if mesh is not None:
                b = mesh.bounds
                if bounds is None:
                    bounds = list(b)
                else:
                    bounds = [
                        min(bounds[0], b[0]),
                        max(bounds[1], b[1]),
                        min(bounds[2], b[2]),
                        max(bounds[3], b[3]),
                        min(bounds[4], b[4]),
                        max(bounds[5], b[5]),
                    ]

        if bounds is None:
            bounds = [0, 0, 0, 0, 0, 0]
        center = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2]

        logger.info("Rendering coronal view...")
        plotter = pv.Plotter(off_screen=True, window_size=window_size)
        plotter.set_background("white")
        plotter.enable_depth_peeling(number_of_peels=10, occlusion_ratio=0.1)

        if nodule_mesh is not None:
            plotter.add_mesh(nodule_mesh, style="surface", color=COLORS["nodule"], opacity=1.0, smooth_shading=True)
        if cyst_mesh is not None:
            plotter.add_mesh(cyst_mesh, style="surface", color=COLORS["cyst"], opacity=1.0, smooth_shading=True)
        if lung_mesh is not None:
            plotter.add_mesh(
                lung_mesh,
                style="wireframe",
                color=COLORS["lung"],
                line_width=0.5,
                opacity=lung_opacity * 0.5,
            )

        camera = get_camera_position("coronal", bounds, center)
        plotter.camera_position = [camera["position"], camera["focal_point"], camera["up"]]

        render_img = plotter.screenshot(return_img=True)
        plotter.close()

        final_img = _add_slice_axis_to_image(render_img, total_axial_slices, spacing, axis_width=AXIS_WIDTH)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        final_img.save(output_path)

        result["success"] = True
        logger.info("Saved coronal 3D rendering with axis to: %s", output_path)
    except Exception as e:
        result["error"] = str(e)
        logger.error("3D rendering failed: %s", e)

    return result


from .base import ToolContext, ToolResult, register_tool  # noqa: E402


def render_3d_view_func(target_structure: str, context: ToolContext) -> ToolResult:
    output_dir = Path(context.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"3d_coronal_{target_structure}.png"

    result = render_3d_coronal_with_axis(
        labelmap_path=context.labelmap_path,
        output_path=str(output_path),
        target_structure=target_structure,
    )

    if result.get("success"):
        total_slices = result.get("total_axial_slices", 0)
        description = (
            "3D coronal rendering generated.\n"
            "View: coronal (anterior to posterior).\n"
            f"Axial slice range: 0 - {total_slices - 1} (total {total_slices}).\n"
            "The left axis shows axial slice indices; top is Head and bottom is Feet.\n"
            "Use the axis to pick target slices and call extract_key_slices.\n"
            "Red=cyst, Yellow=nodule, Green=lung wireframe."
        )
        return ToolResult(
            text=description,
            image_paths=[str(output_path)],
            success=True,
            metadata={
                "target_structure": target_structure,
                "total_axial_slices": total_slices,
            },
        )

    return ToolResult(text=f"Rendering failed: {result.get('error', 'unknown error')}", success=False)


register_tool(
    name="render_3d_view",
    description=(
        "Generate a coronal 3D rendering with an axial index axis. "
        "Use it to inspect global distribution and to locate axial slices."
    ),
    parameters={
        "type": "object",
        "properties": {
            "target_structure": {
                "type": "string",
                "enum": ["cyst", "nodule", "all"],
                "description": "Render target: cyst-only, nodule-only, or all",
            }
        },
        "required": ["target_structure"],
    },
    func=render_3d_view_func,
)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="3D Rendering Tool")
    parser.add_argument("-i", "--input", required=True, help="Labelmap NIfTI path")
    parser.add_argument("-o", "--output", required=True, help="Output image path")
    parser.add_argument("--target", default="all", choices=["cyst", "nodule", "all"], help="Render target")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    res = render_3d_coronal_with_axis(
        labelmap_path=args.input,
        output_path=args.output,
        target_structure=args.target,
    )

    if res.get("success"):
        print(f"Generated 3D view: {args.output}")
    else:
        print(f"Failed: {res.get('error')}")
