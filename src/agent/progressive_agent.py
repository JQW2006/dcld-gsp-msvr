"""GSP+MSVR progressive reasoning agent backend."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..config import ProgressiveConfig, RUNS_DIR
from ..core.dataset import CaseMeta, get_case
from ..core.labelmap import LabelmapBundle, save_labelmap
from ..core.schemas import DiagnosisOutput, IterationTrace
from ..core.segmentation import PrecomputedLabelmapProvider, SegmentationProvider, build_fused_labelmap
from ..core.visualization import DefaultGSPRenderer, DefaultSliceExtractor, GSPRenderer, SliceExtractor
from ..llm.factory import build_llm_client
from ..llm.json_parser import extract_json_object, try_get_dict, try_get_float, try_get_list, try_get_str
from ..tools import build_user_image_message
from .prompts import (
    SYSTEM_PROMPT,
    available_example_images,
    build_case_header,
    final_report_prompt,
    initial_posterior_prompt,
    posterior_update_prompt,
    slice_selection_prompt,
)
from .utils import confidence_level, normalize_diagnosis, normalize_posterior, safe_indices

logger = logging.getLogger(__name__)


class ProgressiveReasoningAgent:
    def __init__(
        self,
        config: ProgressiveConfig | None = None,
        llm_client: Any | None = None,
        segmentation_provider: SegmentationProvider | None = None,
        gsp_renderer: GSPRenderer | None = None,
        slice_extractor: SliceExtractor | None = None,
    ):
        self.config = config or ProgressiveConfig()
        self.client = llm_client or build_llm_client(self.config)
        self.segmentation_provider = segmentation_provider or PrecomputedLabelmapProvider()
        self.gsp_renderer = gsp_renderer or DefaultGSPRenderer()
        self.slice_extractor = slice_extractor or DefaultSliceExtractor()
        self.example_images = available_example_images()
        np.random.seed(self.config.seed)

    def _build_example_messages(self) -> List[Dict[str, Any]]:
        if not self.example_images:
            return []

        img_paths = [item["path"] for item in self.example_images]
        caption_lines = [f"- {item['label']}: {item['caption']}" for item in self.example_images]
        prefix = (
            "The following 4 reference images are prototypes (BHD/LAM/PLCH/LIP). "
            "Use them as fixed diagnostic templates:\n"
            + "\n".join(caption_lines)
        )
        return [build_user_image_message(image_paths=img_paths, prefix_text=prefix)]

    @staticmethod
    def _pack_usage(usage: Dict[str, Any]) -> Dict[str, Any]:
        usage = usage or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        packed = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        for key in ("prompt_tokens_details", "completion_tokens_details"):
            if key in usage:
                packed[key] = usage[key]
        return packed

    @staticmethod
    def _accumulate_usage(total_usage: Dict[str, Any], stage: str, usage: Dict[str, Any]) -> None:
        packed = ProgressiveReasoningAgent._pack_usage(usage)
        total_usage["prompt_tokens"] += packed["prompt_tokens"]
        total_usage["completion_tokens"] += packed["completion_tokens"]
        total_usage["total_tokens"] += packed["total_tokens"]
        total_usage["calls"] += 1
        total_usage["per_call"].append({"stage": stage, **packed})

    def _chat_json(
        self,
        prompt: str,
        image_paths: List[str] | None = None,
        stage: str = "",
    ) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]
        messages.extend(self._build_example_messages())
        messages.append({"role": "user", "content": prompt})

        if image_paths:
            messages.append(
                build_user_image_message(
                    image_paths=image_paths,
                    prefix_text="Images for this round. Output JSON strictly based on visual evidence.",
                )
            )

        chat_result = self.client.chat(messages)
        text = chat_result.content
        usage = self._pack_usage(getattr(chat_result, "usage", {}) or {})
        if not (text or "").strip():
            force_messages = messages + [
                {
                    "role": "user",
                    "content": "Your last output was empty. Now output valid JSON only. Do not leave it empty. No extra text.",
                }
            ]
            force_result = self.client.chat(force_messages)
            force_text = force_result.content or ""
            force_usage = self._pack_usage(getattr(force_result, "usage", {}) or {})
            usage["prompt_tokens"] += force_usage["prompt_tokens"]
            usage["completion_tokens"] += force_usage["completion_tokens"]
            usage["total_tokens"] += force_usage["total_tokens"]
            text = force_text
        try:
            return extract_json_object(text), text, usage
        except Exception:
            repair_prompt = (
                "Convert the following content into valid JSON. Output JSON only:\n"
                f"{text}"
            )
            repair_result = self.client.chat(
                [
                    {"role": "system", "content": "You are a JSON fixer. Output valid JSON only."},
                    {"role": "user", "content": repair_prompt},
                ]
            )
            repaired = repair_result.content
            repair_usage = self._pack_usage(getattr(repair_result, "usage", {}) or {})
            usage["prompt_tokens"] += repair_usage["prompt_tokens"]
            usage["completion_tokens"] += repair_usage["completion_tokens"]
            usage["total_tokens"] += repair_usage["total_tokens"]
            return extract_json_object(repaired), repaired, usage

    def _save_fused_labelmap(self, bundle: LabelmapBundle, output_path: Path) -> LabelmapBundle:
        return save_labelmap(bundle, output_path)

    def run_case(self, case_id: str) -> Dict[str, Any]:
        case = get_case(case_id)
        return self.run(case)

    def run(self, case: CaseMeta) -> Dict[str, Any]:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / case.case_id / run_id
        viz_dir = run_dir / "visualizations"
        run_dir.mkdir(parents=True, exist_ok=True)
        viz_dir.mkdir(parents=True, exist_ok=True)

        model_records: Dict[str, Any] = {"model": self.config.model_choice, "responses": []}
        token_usage: Dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
            "per_call": [],
        }

        seg_result = self.segmentation_provider.segment(case)
        fused_bundle = build_fused_labelmap(seg_result)
        fused_labelmap_path = viz_dir / "labelmap_fused.nii.gz"
        fused_bundle = self._save_fused_labelmap(fused_bundle, fused_labelmap_path)

        gsp_result = self.gsp_renderer.render(str(fused_labelmap_path), str(viz_dir))
        image_3d = gsp_result.image_path
        total_slices = int(gsp_result.total_slices or fused_bundle.data.shape[2])
        case_header = build_case_header(case.case_id, case.clinical_info, total_slices - 1)

        image_3d_paths = [image_3d]

        init_json, raw, usage = self._chat_json(
            initial_posterior_prompt(case_header), image_3d_paths, stage="initial"
        )
        self._accumulate_usage(token_usage, "initial", usage)
        model_records["responses"].append({"stage": "initial", "raw": raw, "json": init_json, "usage": usage})

        posterior = normalize_posterior(try_get_dict(init_json.get("posterior")))
        evidence_all = [str(x) for x in try_get_list(init_json.get("evidence")) if str(x).strip()]

        traces: List[IterationTrace] = []
        history: List[int] = []
        stopped_by_threshold = False
        confidence_value = max(posterior.values())

        for round_idx in range(1, self.config.max_rounds + 1):
            select_json, raw, usage = self._chat_json(
                slice_selection_prompt(case_header, posterior, self.config.max_slices_per_round, history),
                image_3d_paths,
                stage=f"select_round_{round_idx}",
            )
            self._accumulate_usage(token_usage, f"select_round_{round_idx}", usage)
            model_records["responses"].append(
                {"stage": f"select_round_{round_idx}", "raw": raw, "json": select_json, "usage": usage}
            )

            selected = safe_indices(
                try_get_list(select_json.get("slice_indices")),
                max_slice=total_slices - 1,
                max_pick=self.config.max_slices_per_round,
                history=history,
            )
            roi_hints = [str(x) for x in try_get_list(select_json.get("roi_hints"))]

            trace = IterationTrace(
                round_index=round_idx,
                selected_slices=selected,
                roi_hints=roi_hints,
                posterior_before=posterior,
            )

            slice_result = self.slice_extractor.extract(
                ct_path=str(case.ct_path),
                labelmap_path=str(fused_labelmap_path),
                slice_indices=selected,
                output_dir=str(viz_dir),
            )
            slice_image_paths = [e.image_path for e in slice_result.evidences]
            history.extend(selected)

            update_prompt = (
                posterior_update_prompt(case_header, posterior, selected)
                + "\n\nTool outputs this round:\n"
                + "\n".join(f"- {line}" for line in slice_result.texts)
            )
            update_images = image_3d_paths + slice_image_paths
            update_json, raw, usage = self._chat_json(
                update_prompt, update_images, stage=f"update_round_{round_idx}"
            )
            self._accumulate_usage(token_usage, f"update_round_{round_idx}", usage)
            model_records["responses"].append(
                {"stage": f"update_round_{round_idx}", "raw": raw, "json": update_json, "usage": usage}
            )

            posterior = normalize_posterior(try_get_dict(update_json.get("posterior")))
            conf = try_get_float(update_json.get("confidence"), max(posterior.values()))
            if conf <= 0:
                conf = max(posterior.values())

            new_evidence = [str(x) for x in try_get_list(update_json.get("new_evidence")) if str(x).strip()]
            contradictions = [str(x) for x in try_get_list(update_json.get("contradictions")) if str(x).strip()]
            evidence_all.extend(new_evidence)
            evidence_all.extend([f"Contradiction: {x}" for x in contradictions])

            trace.posterior_after = posterior
            trace.confidence_after = conf
            trace.evidence = new_evidence
            traces.append(trace)

            confidence_value = conf
            if conf >= self.config.confidence_threshold:
                stopped_by_threshold = True
                break

        allow_uncertain = confidence_value < self.config.confidence_threshold
        final_json, raw, usage = self._chat_json(
            final_report_prompt(case_header, posterior, evidence_all[:30], allow_uncertain),
            image_3d_paths,
            stage="final",
        )
        self._accumulate_usage(token_usage, "final", usage)
        model_records["responses"].append({"stage": "final", "raw": raw, "json": final_json, "usage": usage})

        diagnosis = normalize_diagnosis(try_get_str(final_json.get("diagnosis")), posterior)
        if allow_uncertain:
            diagnosis = "Uncertain"

        diagnosis_obj = DiagnosisOutput(
            case_id=case.case_id,
            diagnosis=diagnosis,
            posterior=posterior,
            confidence_value=confidence_value,
            confidence_level=confidence_level(confidence_value),
            key_findings=[str(x) for x in try_get_list(final_json.get("key_findings")) if str(x).strip()],
            reasoning=try_get_str(final_json.get("reasoning"), ""),
            rounds_used=len(traces),
            stopped_by_threshold=stopped_by_threshold,
        )

        summary = {
            "case": {
                "case_id": case.case_id,
                "gt_class": case.disease_class,
                "center": case.center,
                "clinical_info": case.clinical_info,
                "ct_path": str(case.ct_path),
                "labelmask_path": str(case.labelmask_path),
            },
            "config": asdict(self.config),
            "diagnosis": diagnosis_obj.to_dict(),
            "traces": [asdict(t) for t in traces],
            "artifacts": {
                "run_dir": str(run_dir),
                "visualization_dir": str(viz_dir),
                "render_3d_base": image_3d,
                "labelmap_fused": str(fused_labelmap_path),
            },
            "token_usage": token_usage,
        }

        (run_dir / "diagnosis.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (run_dir / "model_debug.json").write_text(
            json.dumps(model_records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        logger.info("Finished case=%s, diagnosis=%s, conf=%.3f", case.case_id, diagnosis, confidence_value)
        return summary
