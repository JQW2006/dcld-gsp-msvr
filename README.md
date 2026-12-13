# GSP + MSVR · From a 3D lung view to selected CT slices

**Which slice should a model inspect next, and does it change the model’s initial prediction?** This research backend records each step of a four-class experiment on diffuse cystic lung disease (DCLD).

[Method and design](design.md) · [Reasoning loop](src/agent/progressive_agent.py) · [Quickstart](#quickstart) · [Tests](#tests)

The repository contains code only. Patient data, masks and recorded model responses are excluded. Use de-identified research inputs. Model outputs are experimental.

## How the model checks its predictions

1. **Survey the volume.** Global Spatial Perception (GSP) creates a [coronal 3D rendering](src/tools/render_3d.py) with axial indices. The model assigns initial probabilities to BHD, LAM, PLCH and LIP.
2. **Choose the next slices.** Multistep Self-Verification Reasoning (MSVR) selects axial indices. The [slice extractor](src/tools/extract_slices.py) overlays the segmentation mask on each selected image.
3. **Update and record.** The model records supporting and conflicting evidence, then updates the probabilities. The loop stops at the confidence threshold or the round limit. A result below the threshold is marked `Uncertain`.

## Choose a starting point

| Goal | Entry point |
| --- | --- |
| Inspect a single run | [Single-case CLI](src/cli/run_case.py) and [output files](#outputs) |
| Compare cases at one center | [Batch evaluation](src/cli/run_center_batch.py) |
| Repeat a run without live calls | [Replay client](src/llm/replay_client.py) and your saved responses |
| Explore CT slices interactively | [GemmaLung](https://github.com/JQW2006/GemmaLung), a separate WebGL viewer |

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
Use the `dcld` Conda environment. The live backend calls OpenRouter, so check that your inputs are approved for external processing before running it.

```bash
pip install -r requirements.txt

conda run -n dcld python -m src.cli.run_case \
  --case-id case0001 \
  --model gemini_3_flash \
  --max-rounds 2 \
  --max-slices-per-round 4 \
  --tau 0.9
```

To repeat a run without live calls, replace the example path with your own JSON or JSONL recording.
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
