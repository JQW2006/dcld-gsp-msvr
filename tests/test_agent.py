import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.agent.progressive_agent import ProgressiveReasoningAgent
from src.config import ProgressiveConfig
from src.core.dataset import CaseMeta
from src.core.segmentation import PrecomputedLabelmapProvider
from src.core.visualization import MockGSPRenderer, MockSliceExtractor
from src.llm.mock_client import ScriptedLLMClient


def _write_nifti(path: Path, data: np.ndarray) -> None:
    nii = nib.Nifti1Image(data, affine=np.eye(4))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nii, str(path))


class TestProgressiveAgent(unittest.TestCase):
    def test_run_case_with_scripted_llm(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            ct_path = tmp_dir / "ct.nii.gz"
            labelmap_path = tmp_dir / "labelmap.nii.gz"

            ct_data = np.zeros((8, 8, 8), dtype=np.float32)
            labelmap = np.zeros((8, 8, 8), dtype=np.uint8)
            labelmap[:, :, :] = 1  # lung
            labelmap[2:5, 2:5, 1:4] = 2  # cyst

            _write_nifti(ct_path, ct_data)
            _write_nifti(labelmap_path, labelmap)

            case = CaseMeta(
                case_id="case_test",
                disease_class="BHD",
                center="center_a",
                clinical_info="female, no smoking history",
                ct_path=ct_path,
                labelmask_path=labelmap_path,
            )

            scripted = ScriptedLLMClient(
                responses=[
                    {
                        "posterior": {"BHD": 0.6, "LAM": 0.2, "PLCH": 0.1, "LIP": 0.1},
                        "evidence": ["basal distribution"],
                    },
                    {
                        "slice_indices": [1, 3],
                        "roi_hints": ["basal", "paramediastinal"],
                        "why": ["check basal", "check mediastinal"],
                        "must_use_full_budget": True,
                    },
                    {
                        "posterior": {"BHD": 0.85, "LAM": 0.05, "PLCH": 0.05, "LIP": 0.05},
                        "confidence": 0.85,
                        "new_evidence": ["flattened cysts"],
                        "slice_wise_evidence": {"1": "flattened cysts", "3": "paramediastinal"},
                        "contradictions": [],
                    },
                    {"diagnosis": "BHD", "key_findings": ["BHD pattern"], "reasoning": "consistent with BHD"},
                ]
            )

            config = ProgressiveConfig(
                max_rounds=1,
                max_slices_per_round=2,
                confidence_threshold=0.8,
                llm_backend="openrouter",
            )

            agent = ProgressiveReasoningAgent(
                config=config,
                llm_client=scripted,
                segmentation_provider=PrecomputedLabelmapProvider(),
                gsp_renderer=MockGSPRenderer(),
                slice_extractor=MockSliceExtractor(),
            )

            result = agent.run(case)
            self.assertEqual(result["diagnosis"]["diagnosis"], "BHD")
            self.assertEqual(result["diagnosis"]["rounds_used"], 1)

    def test_uncertain_when_below_threshold(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir = Path(tmp_dir)
            ct_path = tmp_dir / "ct.nii.gz"
            labelmap_path = tmp_dir / "labelmap.nii.gz"

            ct_data = np.zeros((6, 6, 6), dtype=np.float32)
            labelmap = np.zeros((6, 6, 6), dtype=np.uint8)
            labelmap[:, :, :] = 1
            labelmap[1:3, 1:3, 1:3] = 2

            _write_nifti(ct_path, ct_data)
            _write_nifti(labelmap_path, labelmap)

            case = CaseMeta(
                case_id="case_test2",
                disease_class="LAM",
                center="center_b",
                clinical_info="female",
                ct_path=ct_path,
                labelmask_path=labelmap_path,
            )

            scripted = ScriptedLLMClient(
                responses=[
                    {
                        "posterior": {"BHD": 0.4, "LAM": 0.3, "PLCH": 0.2, "LIP": 0.1},
                        "evidence": ["diffuse"],
                    },
                    {
                        "slice_indices": [0, 2],
                        "roi_hints": ["diffuse", "basal"],
                        "why": ["check diffuse", "check basal"],
                        "must_use_full_budget": True,
                    },
                    {
                        "posterior": {"BHD": 0.45, "LAM": 0.35, "PLCH": 0.15, "LIP": 0.05},
                        "confidence": 0.45,
                        "new_evidence": ["ambiguous"],
                        "slice_wise_evidence": {"0": "ambiguous", "2": "ambiguous"},
                        "contradictions": [],
                    },
                    {"diagnosis": "LAM", "key_findings": ["uncertain"], "reasoning": "low confidence"},
                ]
            )

            config = ProgressiveConfig(
                max_rounds=1,
                max_slices_per_round=2,
                confidence_threshold=0.9,
                llm_backend="openrouter",
            )

            agent = ProgressiveReasoningAgent(
                config=config,
                llm_client=scripted,
                segmentation_provider=PrecomputedLabelmapProvider(),
                gsp_renderer=MockGSPRenderer(),
                slice_extractor=MockSliceExtractor(),
            )

            result = agent.run(case)
            self.assertEqual(result["diagnosis"]["diagnosis"], "Uncertain")


if __name__ == "__main__":
    unittest.main()
