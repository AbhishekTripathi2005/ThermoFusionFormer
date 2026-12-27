# ThermoFusionFormer

**Gap-Conditioned Temporal Triplet Selection for Infrared UAV Small-Object Detection**

KIET Group of Institutions, Ghaziabad, India. Aditya Shukla, Abhishek Tripathi, Abhishek Singh, Abhishek Kumar. Faculty mentor: Akash Kumar.

A six-page Streamlit research dashboard and inference application built from the v5 notebook, trained weights, experimental CSVs, and research paper.

[GitHub repository](https://github.com/AbhishekTripathi2005/ThermoFusionFormer)

![Infrared UAV detection dashboard](screenshots/detection.png)

## Run on Windows

From the project directory, double-click `run.bat`. This local workspace includes the installed dashboard dependencies in `.deps`, the pinned OSFormer fork under `vendor/OSFormer`, and both authorized weights in `models/`.

For a clean environment (Python 3.11 recommended, tested here with Python 3.13):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python setup_osformer.py
python -m streamlit run app.py
```

Use compatible PyTorch and torchvision installations for your CPU/CUDA system. The detector automatically uses CUDA when available or CPU otherwise. `run.sh` supports Linux/macOS. The optional `.deps` directory is only a local installation. The complete ZIP contains the paired model files and pinned detector source; install dependencies after extracting. GitHub publication excludes model weights and vendor files.

## Hosted Render deployment

The free Render service uses a lightweight, verified ONNX Runtime export of the original trained model for live video detection. Its build uses the authorized checkpoint URLs, validates their SHA-256 hashes, and verifies the exported raw box coordinates, scores and learned selector logits against PyTorch. No retraining is performed. Live detection on the free service is restricted to short video segments to fit its CPU and memory budget. Actual Render performance must be verified after deployment.

Use `render.yaml` as a Blueprint or configure a Python Web Service with these commands:

- Build: `pip install -r requirements-render.txt && python prepare_render_model.py`
- Start: `python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`

Set `THERMOFUSION_ONNX_MODE=1`, `THERMOFUSION_DEMO_ONLY=0`, `PYTHON_VERSION=3.13.1` and `OMP_NUM_THREADS=1`. Set `THERMOFUSION_BEST_URL` and `THERMOFUSION_NOVELTY_URL` to the two authorized checkpoint download URLs in Render's environment settings. The URLs and original/exported weights should remain outside the Git repository. If no URLs are present, the app displays recorded results.

### Account database

The dashboard requires sign-in once its hosted account database is configured; local development always uses account login. Users can create an account with their name, email and a password of at least 12 characters. Passwords are salted and hashed using Argon2id, with parameterized database queries and a sign-in attempt limit. Sign out clears the user's session and any detection results. Local development uses `.runtime/accounts.sqlite3` by default; this database is excluded from Git.

For the short-term Render evaluation, create a Free PostgreSQL database in the same workspace and region as the web service. Copy its Internal Database URL into the web service's `DATABASE_URL` environment variable, then save and deploy. Account tables are initialized automatically. Render's free PostgreSQL database expires after 30 days. Remove or replace the connection string only when you intend to change the account store.

To create a verified export locally after installing the pinned detector runtime, run `pip install onnx onnxscript onnxruntime` and `python export_onnx.py`. The export is stored under `models/onnx/` and uses the same 640-pixel triplet and normalized gaps as the local checkpoint edition.

## Checkpoints and source

Request the two matching checkpoints directly from the research team through their authorized shared Google Drive folder. Place them under `models/` on your machine:

| File | Size | SHA-256 |
|---|---:|---|
| `antiuav_paper__learned_gumbel__s42_best.pt` | 55,127,052 bytes | `eb4f7d4ab72e7f7d366686333b2dd8a7cb6ab24845548f6179cc821fec8ed278` |
| `antiuav_paper__learned_gumbel__s42_novelty_state.pt` | 414,329 bytes | `04a01895bffa3536c3ae74aba935ea48a5f785f09c9e67ca65a3ab406ba6fd78` |

The checkpoint is a full serialized model with custom classes from the OSFormer repository and dill-serialized notebook hooks. Use only the authorized checkpoint. `setup_osformer.py` checks out the notebook-recorded commit `652d2db83a28d6cd0e2308ba15e121f11000c4da` and fixes the legacy configuration path initialization for local execution. Stock Ultralytics packages are incompatible with the original fork's serialized class paths.

The sidecar strictly restores the learned 3→16→1 selector and three 2→32→1024 GapFiLM networks. The model's actual one-class head produces 5 channels per anchor (four box coordinates and a confidence). The selected three grayscale frames are passed through the original detector after 640×640 letterboxing. The notebook's gap conditioned hook is restored at `neck_2`, `neck_3`, and `neck_4`. An actual CPU forward pass was verified on a synthetic nine-frame window. This verifies execution and compatibility; detection accuracy on real uploaded video is a separate evaluation.

### Inference

1. Open **Infrared UAV Detection**, choose Live checkpoint inference, and upload an infrared MP4 or AVI with at least nine frames.
2. Adjust the confidence threshold and select **Run detection**. The first eight frames warm up the buffer. Subsequent anchor frames use the learned candidate selection and trained GapFiLM modulation.
3. Inspect the selected positions, gaps, and real bounding-box scores. Download the annotated MP4 or CSV. Input video content is processed locally. CPU inference can be slow for long sequences.
4. If weights or the fork are missing, choose **Recorded results demonstration**. Standalone image inference needs a separate compatible checkpoint.

## Research methodology

![Architecture figure from the supplied paper](assets/architecture.png)

A nine-frame window generates six candidates with three frames each. The candidate cues are motion (top-k dilated difference), contrast (local intensity standard deviation), and temporal redundancy (pairwise intensity similarity). The learned MLP adds a correction to the heuristic prior `0.55 M + 0.35 C − 0.25 R`. At evaluation, argmax selects the pattern. Two frame intervals are normalized by eight and condition FiLM features `F' = (1 + gamma(g)) F + beta(g)`.

## Recorded held-out results

Three seeds (42/43/44), sequence split 160/67/91 (318 sequences). Values from `antiuav_paper/summary_mean_std.csv`.

| Model | Precision | Recall | F1 | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| Best fixed gap (1) | 49.39% | 45.38% | 47.27% | 39.81% | 13.48% |
| Learned Gumbel + GapFiLM | 54.44% | 46.85% | 50.36% | 47.07% | 17.87% |

Improvements of 7.26 pp and 4.39 pp respectively over the matched fixed-gap policy. The dashboard focuses on the proposed model and matched temporal policies. The full original experimental artifacts remain in the research data. The v5 latency CSV is empty, and the original cue diagnostics and failure-case figures are reproduced as recorded evidence.

## Demo guide (evaluation)

- **Detection:** use a short real infrared clip; show the selected triplets, actual confidence threshold and exported results.
- **Temporal Sampling:** show how motion/contrast/redundancy influence heuristic selection. Switch to the learned selector to see the restored checkpoint decisions.
- **Research Results:** show ThermoFusionFormer val/test performance, matched temporal policy experiments, error bars, seeds, and training curves.
- **Research Analysis:** show sequence CIs, size/clutter/brightness recall, selection sensitivity, and failure cases.
- **Architecture:** explain the selected three-frame input and gap conditioning, then download the paper from About.

## Source and testing

```
app.py                   Streamlit workspace
src/                     Temporal cues, novelty modules, inference and video processing
antiuav_paper/           Original experimental CSV and figures
assets/                  Actual paper architecture figure
research/                Paper and notebook code
models/                  Authorized local checkpoints (excluded from Git)
vendor/                  Pinned original detector fork (setup script)
screenshots/             Screenshots from local running application
tests/                   Unit tests, checkpoint and dashboard page tests
.github/workflows/       CI
```

Run `python -m pytest -q` (with the local `.deps` directory on PYTHONPATH if using the preinstalled workspace). Checkpoint-dependent tests skip on a clean source checkout until authorized weights and fork are installed. See `test-results.txt` for the local run. The repository contains the complete dashboard source, setup script, paper, research figures, recorded results, tests and checkpoint placement instructions.
