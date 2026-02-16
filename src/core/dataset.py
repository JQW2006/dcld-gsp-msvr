"""Dataset accessor for existing pre-generated CT and labelmask files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from ..config import CASE_LABELS_CSV, CT_DIR, LABELMASK_DIR


@dataclass
class CaseMeta:
    case_id: str
    disease_class: str
    center: str
    clinical_info: str
    ct_path: Path
    labelmask_path: Path


def _normalize_case_id_key(row: Dict[str, str]) -> str:
    for key in row.keys():
        if key.replace("\ufeff", "") == "case_id":
            return key
    raise KeyError("case_id column not found")


def load_all_cases() -> List[CaseMeta]:
    cases: List[CaseMeta] = []
    with CASE_LABELS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return cases

    case_id_key = _normalize_case_id_key(rows[0])
    for row in rows:
        case_id = row[case_id_key].strip()
        ct_path = CT_DIR / f"{case_id}_0000.nii.gz"
        labelmask_path = LABELMASK_DIR / f"{case_id}.nii.gz"
        cases.append(
            CaseMeta(
                case_id=case_id,
                disease_class=row.get("class", "").strip(),
                center=row.get("center", "").strip(),
                clinical_info=row.get("clinical_info", "").strip(),
                ct_path=ct_path,
                labelmask_path=labelmask_path,
            )
        )
    return cases


def get_case(case_id: str) -> CaseMeta:
    for case in load_all_cases():
        if case.case_id == case_id:
            if not case.ct_path.exists():
                raise FileNotFoundError(f"CT file not found: {case.ct_path}")
            if not case.labelmask_path.exists():
                raise FileNotFoundError(f"Labelmask file not found: {case.labelmask_path}")
            return case
    raise ValueError(f"Case not found: {case_id}")
