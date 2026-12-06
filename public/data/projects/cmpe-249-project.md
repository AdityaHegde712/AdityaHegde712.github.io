# CMPE-249-Project: Camera Occupancy in Space the Cameras Can't See

**Repository:** https://github.com/hriday1231/CMPE-249-Project.git  
**Course:** CMPE 249, Intelligent Autonomous Systems, Fall 2026 (Prof. Kaikai Liu)  
**Team:** Hriday Ampavatina, Aditya Hegde, Pramod Yadav  

---

## 1. Executive Summary & Problem Framing

Camera-based 3D semantic occupancy prediction divides the space around an ego vehicle into a 3D voxel grid and classifies each voxel as `free` or as a semantic class (`car`, `road`, `building`, `vegetation`, `terrain`, etc.). Real-world benchmarks such as Occ3D build ground-truth labels from accumulated LiDAR scans and evaluate only camera-visible voxels, leaving model performance in occluded space unmeasured.

`CMPE-249-Project` (`occvis`) addresses this gap by evaluating camera-only 3D occupancy models in simulation using the CARLA split of **UniOcc** (`Carla-2Hz`), where ground-truth labels are derived from simulator 3D meshes and cover every voxel in the grid. The project:
1. Partitions every voxel in each validation frame into **visible**, **occluded** (with four depth-behind-surface bands: `0-1 m`, `1-3 m`, `3-10 m`, `10+ m`), or **unobserved** regions via per-pixel ray casting.
2. Evaluates a **visible-only reference** (perfect perception on visible voxels, `free` everywhere else) to establish the upper bound achievable without behind-surface inference.
3. Trains and evaluates a **Lift-Splat-Shoot (LSS)** depth-based occupancy model (`LSSLifter`) on the full grid, measuring how much of its score comes from visible vs. occluded space.
4. Provides a shared network and evaluation harness for comparing `LSSLifter` (E2) against a projection-based lifter `ProjLifter` (E3, currently a `NotImplementedError` stub in [`occvis/lift_proj.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/lift_proj.py)).

---

## 2. Architecture & Technical Stack

- **Language & Core Stack:** Python 3.12+, PyTorch (`torch>=2.1`), Torchvision (`torchvision>=0.16`), NumPy, Pillow, `tqdm`, Matplotlib, `huggingface_hub`.
- **Package Layout:**
  - [`occvis/data.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/data.py): UniOcc-CARLA dataset loader, coordinate-frame alignment (`CV_TO_UNIOCC`), and voxel geometry utilities.
  - [`occvis/visibility.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/visibility.py): Per-pixel 3D ray-casting visibility classifier (`VISIBLE`, `OCCLUDED`, `UNOBSERVED`) and depth-behind-surface computation.
  - [`occvis/metrics.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/metrics.py): Confusion-matrix `Accumulator` across regions, occlusion-depth bands, and ego-distance bands (`0-10 m`, `10-20 m`, `20-30 m`, `30-40 m`, `40+ m`), computing occupancy IoU, precision, recall, mIoU, and `hit_share`.
  - [`occvis/model.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/model.py): Shared `OccNet` architecture (`ImageEncoder` with ResNet-50 + FPN-style lateral fusion, pluggable `Lifter`, BEV encoder, and FlashOcc-style channel-to-height occupancy head).
  - [`occvis/lift_lss.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/lift_lss.py): `LSSLifter` (E2), implementing Lift-Splat-Shoot depth-distribution lifting over 112 depth bins.
  - [`occvis/lift_proj.py`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/occvis/lift_proj.py): `ProjLifter` (E3), stubbed with `NotImplementedError`.
  - [`scripts/`](file:///C:/Users/hifia/Projects/SJSU_FALL_2026/IAS/Project/scripts/): End-to-end CLI pipeline (`download_data.py`, `make_regions.py`, `reference.py`, `train.py`, `predict.py`, `evaluate.py`, `compare.py`, `show_frame.py`).

---

## 3. End-to-End Execution Pipeline & Data Flow

1. **Dataset (`UniOcc-CARLA` 2 Hz):**
   - **Train:** 1,200 frames across 10 scenes (`Town01`, `Town01_Opt`, `Town02`, `Town03`, `Town04`, `Town04_Opt`, `Town06`, `Town10HD`, `Town10HD_Opt`, `Town15`).
   - **Validation:** 360 frames across 3 held-out scenes (`Town05`, `Town05_Opt`, `Town07`).
   - **Sensors & Grid:** 4 cameras per frame (front, left, right, back; 800x800, 110° FOV), resized to 512x512 with scaled intrinsics `K`. Voxel grid is `200 x 200 x 16` at `0.4 m` resolution, spanning `[-40, 40) m` in `x, y` and `[-2.2, 4.2) m` in `z` (ego/LiDAR frame).
   - **Classes:** 10 semantic classes + `free` (`NUM_CLASSES = 11`, `FREE = 10`). Validation frames contain 5 active occupied classes: `car`, `vegetation`, `road`, `terrain`, `building`.
2. **Visibility Partitioning (`make_regions.py`):**
   - Casts 1 ray per pixel across all 4 cameras (2.56M rays/frame) in `0.1 m` steps.
   - Voxels traversed before or at the first occupied voxel are `visible`; voxels projecting into a camera image but not reached by any ray are `occluded` (binned by distance behind the first surface); voxels outside all 4 camera views are `unobserved`.
3. **Training (`train.py`):**
   - Trains `OccNet` with plain `F.cross_entropy` over all voxels (including occluded ones) using `AdamW` (`lr=2e-4`, `weight_decay=0.01`), linear warmup + cosine decay, `bfloat16` autocast, and gradient clipping (`35.0`) for 24 epochs (`batch=4`, `seed=0`).
4. **Evaluation & Comparison (`evaluate.py`, `compare.py`):**
   - Aggregates per-voxel confusion counts into `counts.npz` and `metrics.json`, then generates `results/tables.md` and plots in `results/figures/`.

---

## 4. Verification, Metrics & Empirical Benchmarks

### 4.1 Validation Set Region Statistics (`results/regions/stats.json`)
Over 360 validation frames (230,400,000 total voxels; 18,637,248 occupied):
- **Visible:** 54.6% of voxels, **30.9%** of occupied voxels, 4.6% occupied rate.
- **Occluded:** 45.0% of voxels, **68.7%** of occupied voxels, 12.4% occupied rate.
- **Unobserved:** 0.4% of voxels, 0.4% of occupied voxels, 8.4% occupied rate.
- **Occlusion by depth behind surface:** `0-1 m` (4.2% of occluded occupied), `1-3 m` (22.4%), `3-10 m` (26.6%), `10+ m` (46.8%).
- **Agreement with UniOcc camera mask:** 83.5% voxel agreement (70.6% visible IoU); 94% of the difference is beyond 20 m where full-resolution rays reach.

### 4.2 Model Results (`results/visible_oracle/metrics.json`, `results/lss/metrics.json`)
- **E2 (`LSSLifter`) Training Run (`results/lss/meta.json`):** 32,241,376 parameters, trained on 1x NVIDIA A40 (`torch 2.8.0+cu129`), 7,200 iterations in 0.41 hours, peak GPU memory 6.58 GB, final loss `0.0603`.
- **Visible-Only Reference:**
  - Full grid: **30.9% IoU**, **31.1% mIoU**, 30.9% recall, 100.0% precision (`hit_share`: 100.0% visible).
  - Visible: 100.0% IoU / mIoU; Occluded: 0.0% IoU / mIoU.
- **LSS (`LSSLifter`):**
  - Full grid: **22.4% IoU**, **15.7% mIoU**, 26.8% recall, 58.1% precision (`hit_share`: 55.4% visible, 43.0% occluded, 1.6% unobserved).
  - Visible: **40.8% IoU**, **21.0% mIoU**, 48.1% recall, 73.1% precision.
  - Occluded: **13.9% IoU**, **10.3% mIoU**, 16.7% recall, 45.4% precision.
  - Occluded by depth (recall / IoU): `0-1 m`: 4.4% / 4.1%; `1-3 m`: 37.6% / 33.2%; `3-10 m`: 16.4% / 12.4%; `10+ m`: 8.0% / 6.8%.
  - Full-grid class IoU: `road` 58.3%, `terrain` 16.5%, `car` 1.9%, `vegetation` 1.0%, `building` 0.7%.

---

## 5. Current Status & Gaps

- **Completed:** E1 (visibility regions, metrics, visible-only reference) and E2 (`LSSLifter` implementation, training on A40, and full evaluation in `results/lss/`).
- **Incomplete / Pending:** E3 (`ProjLifter` in `occvis/lift_proj.py`) is unimplemented (`NotImplementedError`), and `results/tables.md` currently only reflects the visible-only reference (before `compare.py` is re-run with `results/lss`).
