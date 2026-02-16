"""Tool registry and helper exports for dcld-gsp-msvr."""

from .base import (
    TOOL_REGISTRY,
    ToolContext,
    ToolResult,
    build_image_content_block,
    build_user_image_message,
    create_tool_context,
    execute_tool,
    get_available_tools,
    get_tool_definitions,
)
from .extract_slices import extract_axial_slice
from .render_3d import render_3d_coronal_with_axis

# Import to trigger register_tool side effects.
from . import extract_slices as _extract_slices  # noqa: F401
from . import render_3d as _render_3d  # noqa: F401

__all__ = [
    "TOOL_REGISTRY",
    "ToolContext",
    "ToolResult",
    "build_image_content_block",
    "build_user_image_message",
    "create_tool_context",
    "execute_tool",
    "get_available_tools",
    "get_tool_definitions",
    "extract_axial_slice",
    "render_3d_coronal_with_axis",
]
