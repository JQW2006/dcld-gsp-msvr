# dcld-gsp-msvr

Implementation of the GSP + MSVR pipeline for DCLD diagnosis, aligned with the paper pseudocode.
This repository contains code only. No patient data or private assets are included.

## Structure
- `src/tools/render_3d.py`: GSP 3D rendering tool (coronal view with axial index axis)
- `src/tools/extract_slices.py`: axial slice extraction (CT + labelmask overlay)
- `src/agent/progressive_agent.py`: GSP+MSVR reasoning loop
- `src/cli/run_case.py`: single-case CLI
- `src/cli/run_center_batch.py`: center-level batch evaluation

## Data (not included)
Provide your own dataset and point the code to it via environment variables.
Default layout:
```
./data/
  case_labels.csv
  ct/
    case0001_0000.nii.gz
  labelmask/
    case0001.nii.gz
```
- `case_labels.csv` expected columns: `case_id, class, clinical_info` (extra columns are ignored).
- Label IDs in labelmask: `0=background, 1=lung, 2=cyst, 3=nodule`.

Environment variables:
- `DCLD_DATA_ROOT` (default: `./data`)
- `DCLD_CASE_LABELS`, `DCLD_CT_DIR`, `DCLD_LABELMASK_DIR` (override specific paths)
- `DCLD_EXAMPLE_DIR` (optional reference examples for prompts, default: `./assets/examples`)

## Quickstart
Recommended to run in the `dcld` conda environment.

```bash
pip install -r requirements.txt

conda run -n dcld python -m src.cli.run_case \
  --case-id case0001 \
  --model gemini_3_flash \
  --max-rounds 2 \
  --max-slices-per-round 4 \
  --tau 0.9
```

For reproducibility without live calls, you can replay recorded outputs:
```
conda run -n dcld python -m src.cli.run_case \
  --case-id case0001 \
  --llm-backend replay \
  --replay-path ./replays/sample.jsonl
```

## Outputs
Each run writes to:
```
runs/<case_id>/<timestamp>/
  diagnosis.json
  model_debug.json
  visualizations/
```

`runs/` is gitignored by default.

## Tests
Lightweight unit tests (no GPU required):
```bash
conda run -n dcld python -m unittest
```

## Notes
- The OpenRouter API key must be set via `OPENROUTER_API_KEY` when using the live backend.
- 3D rendering depends on `pyvista` + `vtk`.
