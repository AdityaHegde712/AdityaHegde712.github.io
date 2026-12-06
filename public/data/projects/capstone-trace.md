# TRACE: Headless 3D V2X Collaborative Perception Benchmarking, Rate-Perception Evaluation, and Offline Interactive Concept Demo

## 1. Executive Summary & Problem Framing

### 1.1 The Rate-Perception Bottleneck in Collaborative 3D Perception
In multi-agent autonomous driving, single-vehicle (ego-only) LiDAR perception suffers from severe physical limitations: distant vehicles are sparse, and nearby vehicles or roadside structures create complete occlusion blind spots. Connected Autonomous Vehicles (CAVs) resolve these blind spots through Vehicle-to-Everything (V2X) collaborative perception, exchanging intermediate Bird's-Eye View (BEV) feature maps, raw point clouds, or 3D bounding-box detections. However, V2X collaboration introduces a fundamental **rate-perception tradeoff**:
1. **Bandwidth Saturation Under Full-Feature Sharing**: Intermediate fusion architectures such as `AttFuse` transmit dense BEV feature tensors across collaborators—averaging `55,882.03 KB/frame` on `OPV2V/test` Default Towns and `38,464.00 KB/frame` on Culver City—exceeding practical wireless V2X link budgets.
2. **Accuracy Degradation Under Naive Compression**: Dropping to detection-level `Late-Fusion` reduces bandwidth to `2.04–2.75 KB/frame` but forfeits sub-object spatial context, reducing `AP_3D@0.7` relative to `AttFuse` (`0.7815` vs. `0.8152` on Default Towns; `0.6683` vs. `0.7361` on Culver City).
3. **Evaluation & Reproducibility Drift**: Comparing selective communication policies across different voxel grids, detection ranges, post-processing sorting (`global_sort=True` vs. `False`), or training schedules invalidates rate-perception Pareto claims.
4. **Windows CUDA & CI Portability Friction**: Research frameworks like `OpenCOOD` target Linux CUDA environments with legacy `numpy` (`1.x`) and `matplotlib` (`<3.9`) APIs, while team collaborators and CI runners often lack GPUs (`torch` / `spconv` unavailable).

### 1.2 Project Evolution & Advisor-Aligned Scope (CMPE 295A vs. CMPE 295B)
**TRACE V2X** is a San José State University graduate capstone project (CMPE 295A/B) advised by Dr. Kaikai Liu and developed by Aditya Hegde, Rishi Sheth, and Pranav Senghal (`https://github.com/AdityaHegde712/TRACE.git`).

Following advisor feedback on an earlier 2D CARLA static-voting prototype (archived on branch `carla/deprecated`; note that the root `README.md` on `dev` still describes that prior CARLA study), the project pivoted to the standard 3D V2X collaborative perception ecosystem built around **OPV2V**, **OpenCOOD**, and **PointPillars**. Project governance strictly separates completed **CMPE 295A** engineering deliverables from unimplemented **CMPE 295B** research extensions:
- **Implemented & Verified (CMPE 295A)**:
  - Reproducible headless CLI evaluation and training pipeline (`src/trace_v2x/`) wrapping `third_party/OpenCOOD`.
  - Baseline 1 (`AttFuse` vs. `Where2comm` across thresholds `0.01`, `0.05`, `0.10`) and Baseline 2 (`No-Fusion` vs. `Late-Fusion`) evaluated on `OPV2V/test` (`2,720` total frames, `--no-global-sort`).
  - Local `Where2comm` training on native Windows CUDA (`net_epoch17.pth`, `val_loss=0.3226`) with zero hyperparameter drift from `point_pillar_where2comm.yaml`.
  - 3-track Interactive Concept Demo (`PR #24`, commit `17d158f`) providing an offline, self-contained HTML5/Canvas/SVG inspector (`demo_export.py`, `demo_schema.py`, `demo_serve.py`, `demo_ui/index.html`) verified by `133` automated `pytest` and Playwright tests.
- **Documented Roadmap Only (CMPE 295B — Not Yet Implemented)**:
  - **Gap 1 (Primary)**: Temporal communication gating (*when* to communicate across sequential frames) layered above `Where2comm` spatial gating.
  - **Gap 2 (Expandable Stub)**: Diversity-aware spatial querying (*what/who* to query among neighboring CAVs under correlated occlusions), with future sim-to-real transfer checks on `V2V4Real`.

### 1.3 Core Engineering Objectives & Runtime Topology
- **Zero-Drift OpenCOOD Wrapping**: Reuse `third_party/OpenCOOD` models, datasets, voxelization (`[0.4, 0.4, 4]`), and `eval_utils` directly without reimplementing `PointPillars` or `VoxelPostprocessor`.
- **Native Windows CUDA Execution**: Run `Where2comm` training and `OPV2V` inference on an `NVIDIA GeForce RTX 5060 Laptop GPU` (Blackwell `sm_120`) using `torch>=2.11.0` (`cu128`) and `spconv-cu126==2.3.8`, with `PicklableDatasetWrapper` and `mklink /J` directory junctions.
- **Torch-Free CI & Non-GPU Collaboration**: Defer `torch` and `opencood` imports inside function bodies or `__getattr__` so `ruff` linting, `pytest` unit tests, schema validation, and Playwright UI tests execute on CPU-only Ubuntu CI runners without downloading multi-gigabyte CUDA wheels.
- **Offline Single-File Concept Demo**: Package real `OPV2V/test` LiDAR frames, ego `camera0` JPEGs, 3D/BEV boxes, `Where2comm` confidence heatmaps, and Pareto metrics into a deterministic, XSS-escaped standalone `index.html`.

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Pattern: Headless Wrapper & Decoupled 3-Track Demo
`TRACE V2X` is organized as a modular Python 3.12 package (`src/trace_v2x/`) acting as a headless orchestration layer over `third_party/OpenCOOD`, paired with an offline browser-based inspection subsystem.

```text
+-----------------------------------------------------------------------------------+
|                          HEADLESS CLI (src/trace_v2x/cli.py)                      |
|         eval       |       warm-start       |      train      |    export-demo    |
+----------+-------------------+----------------------+-------------------+---------+
           |                   |                      |                   |
           v                   v                      v                   v
+--------------------+ +---------------+ +--------------------+ +-------------------+
| runner.py          | | warm_start.py | | trainer.py         | | demo_export.py    |
| - run_eval()       | | - transfer_   | | - build_training_  | | - load_pareto_    |
| - _scenario_       | |   backbone_   | |   hypes()          | |   metrics()       |
|   validate_dir()   | |   weights()   | | - run_train()      | | - export_demo_    |
|   (mklink /J)      | | - WarmStart   | | - TrainSummary     | |   bundle()        |
| - Forward hooks    | |   Report      | |   (flush=True)     | | - 5k LiDAR cap    |
+---------+----------+ +-------+-------+ +---------+----------+ | - 480x270 JPEG    |
          |                    |                   |            | - 24x64 heatmap   |
          +--------------------+-------------------+            +---------+---------+
                               |                                          |
                               v                                          v
+----------------------------------------------+             +----------------------+
| WINDOWS & DATA LAYER                         |             | demo_data.json       |
| - shims.py: numpy.core, cm.get_cmap, Agg     |             | (artifacts/demo_     |
| - dataloader.py: PicklableDatasetWrapper     |             |  bundle/)            |
+----------------------+-----------------------+             +----------+-----------+
                       |                                                |
                       v                                                v
+----------------------------------------------+             +----------------------+
| vendored third_party/OpenCOOD (PyTorch CUDA) |             | TRACK C (Stdlib)     |
| - PointPillars VFE + Scatter + BaseBEV       |             | - demo_schema.py     |
| - No-Fusion / Late-Fusion / AttFuse / W2C    |             |   validate_demo_data |
| - eval_utils (caluclate_tp_fp, calculate_ap) |             | - demo_serve.py      |
+----------------------+-----------------------+             |   XSS-safe embed &   |
                       |                                     |   ThreadingHTTPServer|
                       v                                     +----------+-----------+
+----------------------------------------------+                        |
| OUTPUT ARTIFACTS                             |                        v
| - metrics.py: EvalRecord JSON/CSV, KB/frame  |             +----------------------+
| - bev_render.py: Headless Agg PNGs (#121212) |             | TRACK B (Browser UI) |
| - checkpoints: net_epoch*.pth, config.yaml   |             | - demo_ui/index.html |
+----------------------------------------------+             |   3 Tabs: Scene 2x3, |
                                                             |   SVG Pareto, System |
                                                             +----------------------+
```

### 2.2 Repository & Package Directory Layout
The repository (`C:\Users\hifia\Projects\Capstone`) contains the `trace_v2x` package, test suite, CI workflows, vendored OpenCOOD, planning artifacts, and course submission reports:

```text
Capstone/
├── .github/
│   ├── pull_request_template.md     # PR template with required "Test changes" section
│   └── workflows/lint.yml           # Torch-free CI: uv sync --locked, ruff, playwright, pytest
├── .agent-tasks/
│   ├── PLAN.md                      # 3-track concept demo plan & frozen demo_data.json schema
│   ├── DECISIONS.md                 # Active sprint rules (CD-001 through CD-005)
│   ├── SPRINT_TRACK_B_RISHI.md      # Non-GPU UI track specification
│   ├── SPRINT_TRACK_C_PRANAV.md     # Non-GPU schema & packager track specification
│   └── archived/                    # Archived baseline_2026_12_01/ plans and decisions
├── docs/
│   ├── GOAL.md                      # Advisor alignment, Baseline 1/2 gates, Where2comm config audit
│   └── research/                    # 32-paper V2X survey, arXiv LaTeX sources, quote audit
├── scripts/
│   └── fetch_arxiv_sources.py       # ArXiv LaTeX source fetcher for quote verification
├── src/trace_v2x/
│   ├── __init__.py                  # Lazy torch-backed exports via __getattr__
│   ├── cli.py                       # Subcommands: eval, warm-start, train, export-demo
│   ├── runner.py                    # Headless evaluation & warm-start verification runners
│   ├── trainer.py                   # Zero-drift Where2comm training loop
│   ├── warm_start.py                # AttFuse -> Where2comm backbone weight transfer
│   ├── metrics.py                   # EvalRecord, payload KB/frame math, JSON/CSV writers
│   ├── bev_render.py                # Headless Matplotlib BEV PNG renderer
│   ├── dataloader.py                # PicklableDatasetWrapper for Windows spawn workers
│   ├── shims.py                     # NumPy 2.x, Matplotlib 3.9+, Agg, and OpenCOOD sys.path shims
│   ├── demo_export.py               # Track A GPU exporter (6 operating points x 2 splits)
│   ├── demo_schema.py               # Track C stdlib-only JSON schema & bounds validator
│   ├── demo_serve.py                # Track C deterministic HTML bundler & local HTTP server
│   └── demo_ui/index.html           # Track B self-contained dark minimal (#121212) inspector
├── tests/
│   ├── fixtures/demo_sample.json    # CPU-only mock bundle for schema, packager, and UI tests
│   ├── test_bev_render.py           # 4 tests: BEV box projection & PNG generation
│   ├── test_cli.py                  # 10 tests: CLI dispatch, resolve_checkpoint_dir, flags
│   ├── test_dataloader.py           # 6 tests: PicklableDatasetWrapper state & DataLoader args
│   ├── test_demo_export.py          # 8 tests: Pareto loading, LiDAR/heatmap downsampling, JPEG b64
│   ├── test_demo_schema.py          # 59 tests: Strict schema, bounds, NaN/bool/base64 rejection
│   ├── test_demo_serve.py           # 16 tests: Deterministic bundling, XSS escaping, HTTP server
│   ├── test_demo_ui.py              # 16 tests: Playwright Chromium DOM, tabs, Canvas, SVG Pareto
│   ├── test_metrics.py              # 7 tests: Payload KB formulas, late-fusion boxes, JSON/CSV
│   ├── test_trainer.py              # 6 tests: Zero-drift hypes, smoke limits, scheduler parity
│   └── test_warm_start.py           # 1 test: Prefix-filtered weight transfer & shape checks
├── third_party/OpenCOOD/            # Vendored OpenCOOD framework (with compiled box_overlaps.pyd)
├── Submissions/                     # CMPE 295A report chapters, contribution logs, figures
├── HANDOFF.md                       # Active session handoff and verification evidence
├── pyproject.toml                   # Python 3.12, dependencies, pytorch-cu128 index, pytest config
└── uv.lock                          # Locked dependency graph
```

### 2.3 Complete Technology & Dependency Breakdown
- **Python Runtime & Packaging**: Python `3.12` (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`), `uv` package manager (`uv.lock`), `hatchling>=1.26` build backend (`[tool.hatch.build.targets.wheel]` includes `src/trace_v2x` alongside legacy package entries).
- **Core Runtime Dependencies** (installed in default `uv sync`):
  - `numpy>=2.5.4`
  - `matplotlib>=3.8.0`
- **Optional GPU / ML Dependencies** (`[project.optional-dependencies] spike` and local Windows CUDA environment):
  - `torch>=2.11.0`, `torchvision>=0.26.0` resolved explicitly from `https://download.pytorch.org/whl/cu128` (`[[tool.uv.index]] name = "pytorch-cu128"`, `explicit = true`) for Blackwell `sm_120` support on the `NVIDIA GeForce RTX 5060 Laptop GPU`.
  - `spconv-cu126` (`2.3.8` per `docs/GOAL.md`) for sparse 3D pillar voxelization (`SpVoxelPreprocessor`).
  - `third_party/OpenCOOD` providing `PointPillars`, `AttFuse` (`point_pillar_attentive_fusion`), `Where2comm` (`point_pillar_where2comm`), `Late-Fusion` (`point_pillar_late_fusion`), and compiled Cython `box_overlaps.cp312-win_amd64.pyd`.
- **Development, Linting & Browser Testing Dependencies** (`[dependency-groups] dev`):
  - `pytest>=8.0` (`testpaths = ["tests"]`, `addopts = "-ra"`)
  - `ruff>=0.11`
  - `playwright>=1.49.0` (Chromium headless browser verification)
- **Dataset**: `OPV2V` (`72` scenarios: `43` train / `9` validate / `20` test, `11,074` unique frames, `37,480` `.pcd`/`.yaml` pairs), with `OPV2V/test` partitioned into `Default Towns` (`2,170` frames) and `Culver City` (`550` frames).

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 CLI Command Dispatch & Subcommand Surface
`src/trace_v2x/cli.py` exposes four subcommands via `argparse` (`prog="trace_v2x"`), each returning JSON summaries to `stdout`:
1. `eval`: Runs `run_eval(...)` for `--model {attfuse,where2comm,no_fusion,late_fusion}`, supporting `--validate-dir`, `--checkpoint`, `--checkpoint-dir`, `--config`, `--scenario`, `--max-samples`, `--comm-thre`, `--save-bev`, `--out-dir`, `--no-global-sort`, and `--num-workers`.
2. `warm-start`: Runs `run_warm_start(...)` to copy matching backbone weights from an `AttFuse` checkpoint into a `Where2comm` model, optionally verifying a forward pass on one real `OPV2V` sample (`--verify-sample`).
3. `train`: Runs `run_train(...)` for `where2comm` with `--config`, `--train-dir`, `--validate-dir`, `--warm-start`, `--epochs`, `--start-epoch`, `--smoke`, `--max-train-batches`, `--max-val-batches`, `--num-workers`, and `--out-dir`.
4. `export-demo`: Runs `export_demo_bundle(...)` to generate `artifacts/demo_bundle/demo_data.json` across the `6 × 2` operating-point/split matrix.

### 3.2 Evaluation & Hook-Based Payload Accounting Flow
When `run_eval(...)` executes in `src/trace_v2x/runner.py`:
1. **Runtime Shims & Device Selection**: Calls `apply_opencood_shims()`, imports `torch` and `opencood`, resolves `checkpoint_dir` if provided, and selects `cuda` if `torch.cuda.is_available()` else `cpu`.
2. **Model Construction & Threshold Override**: `_load_model_for_eval` loads the YAML config and checkpoint (`strict=True`). For `where2comm`, if `--comm-thre` is provided, it overrides `hypes["model"]["args"]["where2comm_fusion"]["communication"]["threshold"]`.
3. **PyTorch Forward Hooks for Bandwidth & Confidence Extraction**:
   - Registers `_scatter_hook` on `model.scatter` to capture `spatial_features` (`(N_agents, C, H, W)`).
   - If `model.fusion_net.naive_communication` exists (`Where2comm`), registers `_comm_hook` to extract the spatial confidence map (`batch_conf[0].sigmoid().max(dim=1)`) and the scalar `comm_rate` (`out[1]`).
4. **Scenario Isolation via Windows Junctions**: `_scenario_validate_dir` creates a temporary directory and runs `cmd /c mklink /J` to symlink only the requested `--scenario` folder, avoiding copying multi-gigabyte point-cloud directories.
5. **Batch Inference & Accounting**:
   - `no_fusion`: Filters `batch_data` to `{"ego": batch_data["ego"]}`, runs `model(batch_data["ego"])`, and records `0.0 KB/frame`.
   - `late_fusion`: Evaluates each CAV independently (`{cav_id: model(cav_content) ...}`), runs `dataset.post_process`, and computes `late_fusion_payload_kb(output_dict, score_thre)`.
   - `attfuse` / `where2comm`: Calls `inference_utils.inference_intermediate_fusion`, then computes `tensor_payload_kb(spatial_feat[0], comm_rate=comm_rate, num_collaborators=max(record_len - 1, 0))`.
6. **AP Scoring & Artifact Emission**: Accumulates TP/FP across IoU thresholds `0.3`, `0.5`, `0.7` via `eval_utils.caluclate_tp_fp`, computes AP via `eval_utils.calculate_ap(result_stat, iou, global_sort)` (where `--no-global-sort` sets `global_sort=False`), optionally renders BEV PNGs via `render_bev_frame`, and writes `metrics.json` and `metrics.csv`.

### 3.3 Training & Warm-Start Pipeline
- **Zero-Drift Config Loading**: `build_training_hypes` in `trainer.py` loads `point_pillar_where2comm.yaml` and mutates only `root_dir` and `validate_dir` (plus `epoches` if `--epochs` or `--smoke` is explicitly passed).
- **Training Loop & Scheduler Parity**: `run_train` builds `train_loader` and `val_loader` via `build_dataloader` (`PicklableDatasetWrapper` when `num_workers > 0`), creates `PointPillarWhere2comm`, optionally loads a warm-start state dict, and steps `cosineannealwarm` using `scheduler.step_update(epoch * num_steps)` at epoch start and `scheduler.step_update(epoch * num_steps + batch_idx)` per batch—matching `third_party/OpenCOOD/opencood/tools/train.py`. Checkpoints (`net_epoch<N>.pth`) and `train_summary.json` are written to `--out-dir` with `flush=True` progress logging.
- **Warm-Start Transfer**: `transfer_backbone_weights` in `warm_start.py` iterates over `dst_state` and copies tensors from `src_state` only when the key starts with `("pillar_vfe.", "scatter.", "backbone.")` and tensor shapes match identically, leaving fusion/head parameters untouched.

### 3.4 3-Track Concept Demo Export, Validation & Bundling Flow
1. **Track A (`demo_export.py`)**: Evaluates all `6` operating points (`no_fusion`, `late_fusion`, `attfuse`, `where2comm_0.01`, `where2comm_0.05`, `where2comm_0.10`) over `frames_per_split` (default `20`) frames in both `default_towns` and `culver_city`, loads the `12` full-split Pareto rows from `metrics.json`, downsamples LiDAR to `5,000` points, encodes ego `camera0` PNGs to `480×270` JPEG base64 URIs, max-pools `Where2comm` confidence heatmaps to `24×64`, and writes `artifacts/demo_bundle/demo_data.json`.
2. **Track C (`demo_schema.py` & `demo_serve.py`)**: Validates the JSON against strict structural and numeric bounds (`validate_demo_data`), escapes `<`, `>`, `&` as `\u003c`, `\u003e`, `\u0026` to prevent HTML script-tag injection, embeds the payload into `<script type="application/json" id="demo-data"></script>` inside `demo_ui/index.html`, writes deterministic UTF-8/LF `artifacts/demo_bundle/index.html`, and optionally serves it over `ThreadingHTTPServer` (`127.0.0.1:8765`).
3. **Track B (`demo_ui/index.html`)**: Parses the embedded JSON (or fetches `./demo_data.json` / reads `<input type="file">`), validates it client-side, and drives three interactive tabs: **Scene Inspector**, **Accuracy vs. Bandwidth**, and **System & Validation**.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Package Entrypoint & Deferred Torch Loading (`src/trace_v2x/__init__.py`)
`__init__.py` exports `EvalRecord`, `compute_payload_kb`, and `render_bev_frame` eagerly because they depend only on stdlib, `numpy`, and `matplotlib`. Conversely, `WarmStartReport` and `transfer_backbone_weights` are gated behind `if TYPE_CHECKING:` and resolved lazily via module-level `__getattr__`. This design guarantees that importing `trace_v2x` during `pytest` collection in a torch-free CI container never triggers a `ModuleNotFoundError: No module named 'torch'`.

### 4.2 Windows & OpenCOOD Compatibility Shims (`src/trace_v2x/shims.py`)
`apply_opencood_shims(opencood_root: Path | None = None)` resolves three runtime incompatibilities between `third_party/OpenCOOD` and modern Windows Python 3.12 environments:
1. **Headless Matplotlib**: Forces `matplotlib.use("Agg")` so PNG rendering never requires a GUI display server.
2. **NumPy 2.x Pickle & Module Compatibility**: OpenCOOD and pickled dataset structures reference `numpy.core` and `numpy.core.multiarray`, which were moved to `numpy._core` in NumPy 2.x. If `not hasattr(np, "core")`, `shims.py` registers `sys.modules.setdefault("numpy.core", np._core)` and `sys.modules.setdefault("numpy.core.multiarray", np._core.multiarray)`.
3. **Matplotlib 3.9+ Colormap API**: Restores `matplotlib.cm.get_cmap` using `matplotlib.colormaps[name or "viridis"]` when absent.
4. **Vendored OpenCOOD Path**: Prepends `third_party/OpenCOOD` to `sys.path` if not already present.

### 4.3 Picklable Multi-Worker DataLoader (`src/trace_v2x/dataloader.py`)
On Windows, `multiprocessing` uses `spawn` rather than `fork`. OpenCOOD datasets hold a `pre_processor` (`SpVoxelPreprocessor`) containing an unpicklable C++ `spconv` `Point2VoxelCPU` handle, which causes `DataLoader(..., num_workers > 0)` to crash during worker spawning.
- **`PicklableDatasetWrapper`**: Implements `__getstate__` to temporarily detach `ds.pre_processor = None` (restoring it in a `finally` block so the main process is unmutated), pickle the dataset bytes, and store `pre_processor_params` and `train`. In `__setstate__`, each spawned worker calls `apply_opencood_shims()`, unpickles the dataset, and reconstructs `self._dataset.pre_processor = build_preprocessor(self._pre_processor_params, self._train)`.
- **`build_dataloader`**: Uses raw `dataset` when `num_workers == 0`, and wraps in `PicklableDatasetWrapper` with `persistent_workers=False` and `prefetch_factor=2` when `num_workers > 0`.

### 4.4 Headless CLI & Evaluation Runner (`src/trace_v2x/cli.py`, `src/trace_v2x/runner.py`)
- **`resolve_checkpoint_dir`**: Inspects a checkpoint directory for `config.yaml` and `latest.pth` (falling back to the last sorted `*.pth` file).
- **Default Paths**:
  - `DEFAULT_ATTFUSE_DIR`: `data/checkpoints/attfuse/pointpillar_attentive_fusion/pointpillar_attentive_fusion`
  - `DEFAULT_LATE_FUSION_DIR`: `data/checkpoints/late_fusion`
  - `DEFAULT_LATE_FUSION_CONFIG`: `third_party/OpenCOOD/opencood/hypes_yaml/point_pillar_late_fusion.yaml`
  - `DEFAULT_WHERE2COMM_CONFIG`: `third_party/OpenCOOD/opencood/hypes_yaml/point_pillar_where2comm.yaml`
  - `DEFAULT_VALIDATE_DIR`: `data/opv2v/validate`
- **Global Sort Parity (`--no-global-sort`)**: `cli.py` passes `global_sort=not args.no_global_sort` to `run_eval`. Setting `--no-global-sort` matches OpenCOOD's per-frame/standard AP integration protocol (`eval_utils.calculate_ap(..., False)`).

### 4.5 Local Training & Backbone Warm-Start (`src/trace_v2x/trainer.py`, `src/trace_v2x/warm_start.py`)
- **`resolve_train_limits`**: When `--smoke` is enabled, caps training to `1` epoch (unless `--epochs` is set), `SMOKE_MAX_TRAIN_BATCHES = 16`, and `SMOKE_MAX_VAL_BATCHES = 8`.
- **`TrainSummary` & `WarmStartReport`**: Frozen slotted dataclasses serializable via `.to_dict()` to `train_summary.json` and `<out_ckpt>.report.json`.
- **`build_warm_start_checkpoint`**: Loads `AttFuse` weights on CPU (`weights_only=False`), runs `transfer_backbone_weights` over `WARM_START_PREFIXES = ("pillar_vfe.", "scatter.", "backbone.")`, enforces `model.load_state_dict(merged, strict=True)`, and saves both the `.pth` checkpoint and `.report.json`.

### 4.6 Communication Payload & Accuracy Metrics (`src/trace_v2x/metrics.py`)
- **`EvalRecord`**: Frozen slotted dataclass storing `model_name`, `comm_thre`, `ap_30`, `ap_50`, `ap_70`, `avg_kb_per_frame`, `num_samples`, and `scenario`.
- **Intermediate Fusion Payload (`compute_payload_kb` / `tensor_payload_kb`)**:
  $$\text{Payload (KiB/frame)} = \frac{\text{numel}(\text{tensor}) \times \text{element\_size} \times \text{comm\_rate} \times \text{num\_collaborators}}{1024}$$
  For `AttFuse`, `comm_rate = 1.0`. For `Where2comm`, `comm_rate` is captured directly from `naive_communication`'s forward hook output (`out[1]`).
- **Late-Fusion Payload (`late_fusion_payload_kb`)**: Iterates over all CAVs except `"ego"`, applies `torch.sigmoid(cav_out["psm"].permute(0, 2, 3, 1)).reshape(-1)`, counts boxes exceeding `score_threshold`, and multiplies by `32` bytes (`7` float32 box coordinates + `1` float32 score) divided by `1024.0`.
- **Writers**: `write_metrics_json` (UTF-8 indented JSON) and `write_metrics_csv` (UTF-8 CSV with `lineterminator="\n"`).

### 4.7 Headless BEV Visualization (`src/trace_v2x/bev_render.py`)
- **`project_boxes_3d_to_bev`**: Normalizes `(N, 8, 3)` 3D corner boxes or `(N, 4, 2)` 2D boxes into `(N, 4, 2)` XY polygons.
- **`render_bev_frame`**: Renders a `12 × 4.2` inch `150 DPI` dark (`#121212`) Matplotlib figure over default bounds `x_range=(-140.8, 140.8)` and `y_range=(-40.0, 40.0)`. Layers optional `confidence_map` (`inferno`, `alpha=0.45`), rasterized LiDAR scatter (`s=0.35`, `#8C96A0`), ground-truth polygons (`#00FF66`), and predicted polygons (`#00E5FF`).

### 4.8 3-Track Interactive Concept Demo (`demo_export.py`, `demo_schema.py`, `demo_serve.py`, `demo_ui/index.html`)
- **Track A Exporter (`demo_export.py`)**:
  - `boxes_to_bev_list`: Converts `(N, 8, 3)` corner arrays into `[cx, cy, dx, dy, yaw]` 5-tuples rounded to 3–4 decimals.
  - `downsample_lidar_xy`: Filters points to `[-140.8, 140.8] × [-40.0, 40.0]` m and deterministically subsamples via `np.linspace` to at most `5,000` points/frame.
  - `downsample_conf_heatmap`: Max-pools the 2D `Where2comm` sigmoid confidence grid into `(24, 64)` cells clamped to `[0.0, 1.0]`.
  - `encode_camera0_jpeg_b64`: Reads `<timestamp>_camera0.png` beside the ego `.pcd`/`.yaml` file, bilinear-resizes to `480×270`, encodes as `quality=75` optimized JPEG, and prefixes `data:image/jpeg;base64,`.
- **Track C Schema & Packager (`demo_schema.py`, `demo_serve.py`)**:
  - Zero third-party dependencies (stdlib only: `base64`, `binascii`, `math`, `json`, `argparse`, `http.server`).
  - `validate_demo_data` rejects `bool` as numbers, `NaN`/`Inf`, duplicate frame indices, `>5,000` LiDAR points, malformed JPEG base64 URIs, non-rectangular or out-of-range `[0, 1]` heatmaps, and missing operating points (requiring all `12` Pareto rows and all `6` predictions per frame).
  - `bundle_demo_html` verifies `DATA_SLOT` appears exactly once, validates `demo_data.json`, serializes with `ensure_ascii=True, allow_nan=False, sort_keys=True`, escapes `<`, `>`, `&`, and writes LF-only UTF-8 HTML.
- **Track B Viewer (`demo_ui/index.html`)**:
  - **Tab 1 (Scene Inspector)**: 2×3 responsive grid (`#121212` background, `#1a1a1a` panels): (1,1) `No-Fusion` BEV Canvas, (1,2) `AttFuse` BEV Canvas, (1,3) Legend & per-frame Recovery Summary table (computing greedy nearest-center matching within `MATCH_RADIUS_M = 2.5` m to highlight blind-spot recoveries in `#fbbf24` gold glow vs. missed GT in `#f87171` red and matched GT in `#4ade80` green), (2,1) `Where2comm` BEV Canvas with optional `rgba(245, 158, 11, ...)` heatmap overlay, (2,2) `480×270` Ego Front Camera (`camera0`), and (2,3) Selected Operating Point telemetry card (`KB/frame`, split `AP@0.7`, scenario ID, bandwidth reduction vs. `AttFuse`). Supports `Zoom 150m` (`±75m × ±35m`) vs. `Full 280m` (`±140.8m × ±40m`), `20m` concentric range rings (`20..120m`), and `700ms` frame playback.
  - **Tab 2 (Accuracy vs. Bandwidth)**: Interactive SVG Pareto plot (`viewBox="0 0 760 320"`, Y-axis `50%–85%` `AP@0.7`, X-axis `log(1 + KB/frame)`), dashed Pareto frontier polyline, and clickable/keyboard-accessible `Where2comm` threshold nodes synchronized with Tab 1.
  - **Tab 3 (System & Validation)**: Live bundle schema status, split/frame/LiDAR/camera counts, 3-Track architecture summary, OPV2V config parity card, and CMPE 295B Research Gap Roadmap.

### 4.9 Torch-Free CI & Linting Pipeline (`.github/workflows/lint.yml`)
On every push or pull request to `dev` or `main`, GitHub Actions (`ubuntu-latest`, Python `3.12`) executes:
1. `uv sync --locked` (installs only core + dev groups; deliberately omits `--extra spike` so `torch`, `carla`, and `ultralytics` are not downloaded).
2. `uv run ruff check .`
3. `uv run playwright install chromium --with-deps`
4. `uv run pytest -q` (tests requiring `torch` use `pytest.importorskip("torch")` or duck-typed mocks).

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 OPV2V/test Baseline Replication (`--no-global-sort`)
All `12` operating-point evaluations were executed on `OPV2V/test` (`2,170` Default Towns frames; `550` Culver City frames) with `global_sort=False`. `Where2comm` evaluations use locally trained checkpoint `net_epoch17.pth` (`val_loss=0.3226`).

| Split | Method | `comm_thre` | `AP_3D@0.5` | `AP_3D@0.7` | `Avg KB/frame` | Samples | Bandwidth vs. AttFuse |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Default Towns** | `AttFuse` | `—` | `0.9053` | `0.8152` | `55,882.03` | `2,170` | `1.00×` (reference) |
| **Default Towns** | `Where2comm` | `0.01` | `0.8423` | `0.7149` | `31,741.67` | `2,170` | `1.76×` reduction |
| **Default Towns** | `Where2comm` | `0.05` | `0.8441` | `0.7311` | `1,190.34` | `2,170` | `46.95×` reduction |
| **Default Towns** | `Where2comm` | `0.10` | `0.7974` | `0.6946` | `279.41` | `2,170` | `200.00×` reduction |
| **Default Towns** | `Late-Fusion` | `—` | `0.8587` | `0.7815` | `2.04` | `2,170` | `27,393×` reduction |
| **Default Towns** | `No-Fusion` | `—` | `0.7885` | `0.6513` | `0.00` | `2,170` | No V2X transmission |
| **Culver City** | `AttFuse` | `—` | `0.8546` | `0.7361` | `38,464.00` | `550` | `1.00×` (reference) |
| **Culver City** | `Where2comm` | `0.01` | `0.8352` | `0.6561` | `22,399.03` | `550` | `1.72×` reduction |
| **Culver City** | `Where2comm` | `0.05` | `0.8142` | `0.6535` | `1,466.72` | `550` | `26.22×` reduction |
| **Culver City** | `Where2comm` | `0.10` | `0.7395` | `0.6066` | `376.99` | `550` | `102.03×` reduction |
| **Culver City** | `Late-Fusion` | `—` | `0.7991` | `0.6683` | `2.75` | `550` | `13,987×` reduction |
| **Culver City** | `No-Fusion` | `—` | `0.7020` | `0.5526` | `0.00` | `550` | No V2X transmission |

### 5.2 Local Where2comm Training & Concept Demo Bundle Verification
- **Local Training**: Bypassed SJSU HPC by training `PointPillarWhere2comm` on Aditya's `NVIDIA GeForce RTX 5060 Laptop GPU` (`net_epoch17.pth`, lowest `val_loss=0.3226`). Config audit in `docs/GOAL.md` confirmed zero hyperparameter drift from `point_pillar_where2comm.yaml` (`voxel_size: [0.4, 0.4, 4]`, `cav_lidar_range: [-140.8, -38.4, -3, 140.8, 38.4, 1]`, `Adam` `lr: 2e-4`, `cosineannealwarm`, `max_cav: 5`).
- **Generated Concept Demo Artifacts** (`artifacts/demo_bundle/`):
  - `demo_data.json`: `4,758,419` bytes (`~4.54 MB`) containing `20` frames/split, `5,000` LiDAR points/frame, `480×270` ego `camera0` JPEGs, and all `12` Pareto rows.
  - `index.html`: `4,802,189` bytes (`~4.58 MB`) self-contained offline HTML bundle.

### 5.3 Automated Test Suite & Linter Verification
Executed directly in this workspace against branch `dev` (`17d158f`):
- **Linter (`uv run --no-sync ruff check .`)**: Exit code `0` (`All checks passed!`).
- **Test Suite (`uv run --no-sync pytest`)**: **`133 passed in 75.75s`**:
  - `tests/test_bev_render.py`: `4` passed
  - `tests/test_cli.py`: `10` passed
  - `tests/test_dataloader.py`: `6` passed
  - `tests/test_demo_export.py`: `8` passed
  - `tests/test_demo_schema.py`: `59` passed
  - `tests/test_demo_serve.py`: `16` passed
  - `tests/test_demo_ui.py`: `16` passed (Playwright headless Chromium UI tests)
  - `tests/test_metrics.py`: `7` passed
  - `tests/test_trainer.py`: `6` passed
  - `tests/test_warm_start.py`: `1` passed

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Implemented Countermeasures & Engineering Trade-offs
| Failure Mode / Constraint | Root Cause | Implemented Countermeasure | Architectural Trade-off |
| --- | --- | --- | --- |
| **Windows `DataLoader` `spawn` crash** | `SpVoxelPreprocessor` holds unpicklable C++ `spconv` `Point2VoxelCPU` handle | `PicklableDatasetWrapper` strips `pre_processor` in `__getstate__` and rebuilds it in worker `__setstate__` | Slight worker-init CPU overhead (`persistent_workers=False`) vs. clean multi-worker speedup on Windows |
| **OpenCOOD `numpy` / `matplotlib` breakage** | NumPy 2.x removed `numpy.core`; Matplotlib 3.9+ removed `cm.get_cmap` | `apply_opencood_shims()` aliases `numpy._core` and restores `get_cmap` before `opencood` imports | Avoids patching `third_party/OpenCOOD` source files, keeping vendored upstream clean |
| **CI downloading 2.6 GB CUDA `torch`** | `pytest` collection importing `torch` at module import time | Deferred `torch` imports inside functions and `__init__.py` `__getattr__`; `pytest.importorskip("torch")` | Requires discipline on new modules; keeps CI fast and torch-free |
| **Slow scenario-level evaluation setup** | Copying gigabytes of `.pcd`/`.yaml` files to isolate one scenario | `_scenario_validate_dir` uses Windows `cmd /c mklink /J` directory junctions in a temp dir | Windows-specific (`mklink /J`); instant zero-copy scenario isolation |
| **HTML `<script>` injection in offline demo** | Embedding arbitrary JSON inside `<script id="demo-data">` | `demo_serve.py` escapes `<`, `>`, `&` to `\u003c`, `\u003e`, `\u0026` and enforces `allow_nan=False` | Minimal string-replacement cost; safe offline HTML sharing |
| **Frontend build complexity vs. non-GPU team** | Heavy React/Vite toolchains slow down 100% non-GPU sprint tracks | Single-file `demo_ui/index.html` (`1,099` lines) using native Canvas 2D + SVG + CSS Grid | Manual DOM wiring instead of component framework, but zero build step and offline-portable |
| **Late-Fusion vs. Intermediate-Fusion accounting** | Late-fusion transmits boxes, not dense BEV tensors | `late_fusion_payload_kb` analytically counts `32` bytes/box (`7` coords + `1` score) above `score_threshold` | Excludes protocol/packet framing overhead; provides exact lower-bound comparison |

### 6.2 Documented Limitations & CMPE 295B Research Roadmap (Not Yet Implemented)
1. **Temporal Communication Gating (Gap 1 — Pending Advisor Direction)**: `Where2comm` evaluates each frame independently (`round=1` spatial gating). Temporal gating to suppress redundant transmissions across static or predictable `OPV2V` sequences is documented in `docs/GOAL.md` and `Submissions/Report_First_2_Chapters/` as the primary CMPE 295B target, but **no temporal gating code exists in `src/trace_v2x/`**.
2. **Diversity-Aware Spatial Querying (Gap 2 — Stubbed)**: Selecting collaborators with non-correlated blind spots (`PeerDiversityRouter`) and evaluating sim-to-real transfer on `V2V4Real` are deferred until Gap 1 produces a measured Rate-Perception outcome against Baseline 1.
3. **Demo UI Box Matching Heuristic**: In `demo_ui/index.html`, the Recovery Summary table uses greedy Euclidean center-distance matching (`MATCH_RADIUS_M = 2.5` m) for visual blind-spot highlighting, whereas official `AP_3D@0.5/0.7` metrics in `pareto_metrics` come strictly from OpenCOOD's 3D IoU `eval_utils`.
4. **Root `README.md` Staleness**: The root `README.md` on `dev` still describes the deprecated 2D CARLA correlated-failure study (`carla/deprecated`); active V2X documentation resides in `docs/GOAL.md`, `HANDOFF.md`, and `Submissions/`.
