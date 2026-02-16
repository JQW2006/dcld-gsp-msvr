# dcld-gsp-msvr Design Doc (Backend)

This document describes the backend-only implementation of the GSP + MSVR pipeline for DCLD diagnosis. It is aligned with the paper pseudocode and emphasizes modularity and reproducibility.

## 1. Scope
- Task: DCLD subtype diagnosis (BHD/LAM/PLCH/LIP) from CT + labelmask.
- Pipeline: Global Spatial Perception (GSP) + Multistep Self-Verification Reasoning (MSVR).
- Backend only: no UI and no training code.

## 2. Data (Not Included)
Expected dataset layout:
```
./data/
  case_labels.csv
  ct/
    case0001_0000.nii.gz
  labelmask/
    case0001.nii.gz
```
- `case_labels.csv` columns: `case_id, class, clinical_info` (extra columns are ignored).
- CT: `${DCLD_CT_DIR}/case****_0000.nii.gz`
- Labelmask: `${DCLD_LABELMASK_DIR}/case****.nii.gz`
  - Label IDs: 0=background, 1=lung, 2=cyst, 3=nodule

## 3. Modules
```
dcld-gsp-msvr/
├── design.md
├── README.md
├── requirements.txt
├── .env.template
└── src/
    ├── config.py
    ├── core/
    │   ├── dataset.py
    │   ├── labelmap.py
    │   ├── schemas.py
    │   └── segmentation.py
    ├── core/visualization.py
    ├── tools/
    │   ├── base.py
    │   ├── render_3d.py
    │   └── extract_slices.py
    ├── llm/
    │   ├── client_base.py
    │   ├── factory.py
    │   ├── openrouter_client.py
    │   ├── replay_client.py
    │   └── json_parser.py
    ├── agent/
    │   ├── prompts.py
    │   ├── progressive_agent.py
    │   └── utils.py
    └── cli/
        ├── run_case.py
        └── run_center_batch.py
```

## 4. Pipeline (Aligned with Paper Pseudocode)
1. **Segmentation**
   - `SegmentationProvider` loads precomputed masks (default) or can be replaced by a real segmentation model.
   - `labelmap_fused.nii.gz` is produced for downstream rendering and slice extraction.

2. **Global Spatial Perception (GSP)**
   - Tool: `render_3d_view` (coronal view with axial index axis).
   - Output: a single compact 3D visualization used to estimate spatial distribution patterns.

3. **Initial Posterior**
   - LLM receives GSP image + clinical info and outputs an initial posterior over {BHD, LAM, PLCH, LIP}.

4. **MSVR Loop (t=1..T)**
   - LLM selects `M` axial slice indices guided by current hypothesis.
   - Tool: `extract_key_slices` generates CT+mask overlays for those slices.
   - LLM updates posterior and provides evidence and contradictions.
   - Stop when confidence ≥ `tau` or after `T` rounds.

5. **Final Report**
   - Output diagnosis, key findings, and reasoning. If confidence < `tau`, the final label is `Uncertain`.

## 5. Tools
- `render_3d_view`:
  - Coronal 3D rendering with an axial index axis.
- `extract_key_slices`:
  - Axial CT slice overlayed with labelmask (lung/cyst/nodule).

## 6. Prompts
Prompts are strictly JSON-only outputs:
- `initial_posterior_prompt`
- `slice_selection_prompt`
- `posterior_update_prompt`
- `final_report_prompt`

The prompt requires a full 4-class posterior that sums to 1 and enforces using the full slice budget `M` whenever possible.

## 7. Reproducibility
- `llm_backend=openrouter` (default): live API calls.
- `llm_backend=replay`: replay a JSON/JSONL file of recorded model outputs.

## 8. Outputs
For each case:
```
runs/<case_id>/<timestamp>/
├── diagnosis.json
├── model_debug.json
└── visualizations/
    ├── 3d_coronal_all.png
    ├── slice_axial_*.png
    └── labelmap_fused.nii.gz
```

## 9. Known Issues
- OpenRouter routing errors (e.g., provider unavailability) are retried automatically, but intermittent failures can still occur.
- 3D rendering requires a working `pyvista` + `vtk` stack.
