"""Tool registry and helper utilities for GSP+MSVR."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolContext:
    """Runtime context passed into tool calls."""

    session_id: str
    ct_path: str
    labelmap_path: str
    output_dir: str
    clinical_info: Optional[str] = None


@dataclass
class ToolResult:
    """Structured tool output.

    Notes:
    - OpenRouter/OpenAI tool role does not support multimodal content.
    - Tools return text + image paths, and the agent builds user messages.
    """

    text: str
    image_paths: List[str] = field(default_factory=list)
    success: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def get_image_mime_type(image_path: str) -> str:
    suffix = Path(image_path).suffix.lower()
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return mime_types.get(suffix, "image/png")


def build_image_content_block(image_path: str) -> Dict[str, Any]:
    image_base64 = image_to_base64(image_path)
    mime_type = get_image_mime_type(image_path)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
    }


def build_user_image_message(image_paths: List[str], prefix_text: str = "Tool-generated images:") -> Dict[str, Any]:
    content = [{"type": "text", "text": prefix_text}]
    for path in image_paths:
        content.append(build_image_content_block(path))
    return {"role": "user", "content": content}


def create_image_content_block(image_path: str, description: str = "") -> List[Dict[str, Any]]:
    """Deprecated: kept for backward compatibility."""

    import warnings

    warnings.warn(
        "create_image_content_block is deprecated; use ToolResult + build_user_image_message",
        DeprecationWarning,
        stacklevel=2,
    )

    image_base64 = image_to_base64(image_path)
    mime_type = get_image_mime_type(image_path)

    content_blocks: List[Dict[str, Any]] = []
    if description:
        content_blocks.append({"type": "text", "text": description})
    content_blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_base64}"}})
    return content_blocks


def create_tool_context(
    session_id: str,
    ct_path: str,
    labelmap_path: str,
    output_dir: str,
    clinical_info: Optional[str] = None,
) -> ToolContext:
    return ToolContext(
        session_id=session_id,
        ct_path=ct_path,
        labelmap_path=labelmap_path,
        output_dir=output_dir,
        clinical_info=clinical_info,
    )


TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_tool(name: str, description: str, parameters: Dict[str, Any], func: Callable):
    TOOL_REGISTRY[name] = {
        "name": name,
        "description": description,
        "parameters": parameters,
        "function": func,
    }


def get_tool_definitions() -> List[Dict[str, Any]]:
    tools = []
    for name, tool_info in TOOL_REGISTRY.items():
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool_info["name"],
                    "description": tool_info["description"],
                    "parameters": tool_info["parameters"],
                },
            }
        )
    return tools


def execute_tool(tool_name: str, arguments: Dict[str, Any], context: ToolContext) -> ToolResult:
    if tool_name not in TOOL_REGISTRY:
        return ToolResult(text=f"Error: unknown tool '{tool_name}'", success=False)

    tool_func = TOOL_REGISTRY[tool_name]["function"]
    try:
        result = tool_func(context=context, **arguments)
        if isinstance(result, ToolResult):
            return result
        if isinstance(result, list):
            text_parts = []
            for block in result:
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            return ToolResult(text="\n".join(text_parts) if text_parts else "Tool executed.", success=True)
        return ToolResult(text=str(result), success=True)
    except Exception as e:
        return ToolResult(text=f"Tool execution failed: {str(e)}", success=False)


def get_available_tools() -> List[str]:
    return list(TOOL_REGISTRY.keys())
