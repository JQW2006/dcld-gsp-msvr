"""Prompt templates for GSP+MSVR reasoning."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_DIR = Path(os.getenv("DCLD_EXAMPLE_DIR", str(PROJECT_ROOT / "assets" / "examples")))

EXAMPLE_IMAGES = [
    {
        "label": "BHD",
        "path": EXAMPLE_DIR / "BHD.png",
        "caption": "Prototype BHD: large flattened paramediastinal/basal/subpleural cysts; yellow boxes highlight key regions.",
    },
    {
        "label": "LAM",
        "path": EXAMPLE_DIR / "LAM.png",
        "caption": "Prototype LAM: diffuse, uniform, round thin-walled cysts across the lungs.",
    },
    {
        "label": "PLCH",
        "path": EXAMPLE_DIR / "PLCH.png",
        "caption": "Prototype PLCH: upper-lobe predominance, can include nodules; cysts can be bizarre-shaped.",
    },
    {
        "label": "LIP",
        "path": EXAMPLE_DIR / "LIP.png",
        "caption": "Prototype LIP: more random distribution; often more regular cysts than BHD.",
    },
]


SYSTEM_PROMPT = """You are a radiology and pulmonary expert for diffuse cystic lung diseases (DCLD).
You must perform 3D->2D progressive diagnosis: first interpret the global 3D distribution, then actively select axial slices for morphological verification, and iteratively update the posterior.

Label set is fixed to: BHD, LAM, PLCH, LIP.
You must follow:
1) The posterior must be a complete 4-class distribution that sums to 1.
2) Do NOT invent findings not supported by the images.
3) Use ONLY the provided images and clinical info.
4) Output JSON only (no extra text).
5) In each slice-selection step, use the full budget M whenever possible (output exactly M unique slice indices unless total slices < M).
6) For each selected slice, specify its diagnostic purpose.

Prototype reminders (use as optional priors if reference images are provided):
- BHD: lower-lobe, subpleural, paramediastinal; irregular/flattened large cysts; pneumothorax/family history.
- LAM: diffuse and uniform, many round thin-walled cysts; often women of childbearing age.
- PLCH: upper-lobe predominance with basal sparing; smoking-related; nodules may appear early.
- LIP: random distribution along vessels; often more regular than BHD; less pneumothorax history.

BHD evidence rule:
- If BHD is favored, evidence must cover at least two of:
  a) paramediastinal cysts;
  b) subpleural cysts;
  c) basal flattened/plate-like cysts.
"""


def available_example_images() -> List[Dict[str, str]]:
    usable: List[Dict[str, str]] = []
    for item in EXAMPLE_IMAGES:
        if item["path"].exists():
            usable.append(
                {
                    "label": item["label"],
                    "path": str(item["path"]),
                    "caption": item["caption"],
                }
            )
    return usable


def build_case_header(case_id: str, clinical_info: str, max_slice: int) -> str:
    return (
        f"Case: {case_id}\n"
        f"Clinical info: {clinical_info or 'N/A'}\n"
        f"Axial slice index range: [0, {max_slice}]"
    )


def initial_posterior_prompt(case_header: str) -> str:
    return (
        f"{case_header}\n\n"
        "You have seen the 3D coronal rendering (with axial index axis)."
        "Provide the initial posterior and key 3D evidence.\n"
        "Output JSON:\n"
        "{\n"
        '  "posterior": {"BHD":0.0,"LAM":0.0,"PLCH":0.0,"LIP":0.0},\n'
        '  "evidence": ["..."]\n'
        "}"
    )


def slice_selection_prompt(case_header: str, posterior: Dict[str, float], max_pick: int, history: List[int]) -> str:
    return (
        f"{case_header}\n\n"
        f"Current posterior: {posterior}\n"
        f"Slice budget M={max_pick}.\n"
        f"History (already viewed slices): {history}\n"
        "Select exactly M unique axial slice indices to maximize diagnostic evidence gain.\n"
        "If BHD is favored, ensure verification of paramediastinal/subpleural/basal flattened cyst evidence.\n"
        "Output JSON:\n"
        "{\n"
        '  "slice_indices": [12, 45, 87, 140],\n'
        '  "roi_hints": ["paramediastinal", "subpleural", "basal"],\n'
        '  "why": ["purpose for each slice"],\n'
        '  "must_use_full_budget": true\n'
        "}"
    )


def posterior_update_prompt(case_header: str, prev_posterior: Dict[str, float], selected: List[int]) -> str:
    return (
        f"{case_header}\n\n"
        f"Previous posterior: {prev_posterior}\n"
        f"Slices viewed this round: {selected}\n"
        "You have seen the 2D axial slices (CT + mask overlay) and the 3D view."
        "Update the posterior by integrating global distribution and slice morphology.\n"
        "Output JSON:\n"
        "{\n"
        '  "posterior": {"BHD":0.0,"LAM":0.0,"PLCH":0.0,"LIP":0.0},\n'
        '  "confidence": 0.0,\n'
        '  "new_evidence": ["..."],\n'
        '  "slice_wise_evidence": {"12": "...", "45": "..."},\n'
        '  "contradictions": ["..."]\n'
        "}"
    )


def final_report_prompt(case_header: str, posterior: Dict[str, float], evidence: List[str], allow_uncertain: bool) -> str:
    label_hint = "BHD|LAM|PLCH|LIP|Uncertain" if allow_uncertain else "BHD|LAM|PLCH|LIP"
    return (
        f"{case_header}\n\n"
        f"Final posterior: {posterior}\n"
        f"Accumulated evidence: {evidence}\n"
        "Provide the final diagnosis report.\n"
        "Output JSON:\n"
        "{\n"
        f'  "diagnosis": "{label_hint}",\n'
        '  "key_findings": ["..."],\n'
        '  "reasoning": "..."\n'
        "}"
    )
