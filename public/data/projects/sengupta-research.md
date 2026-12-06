# LAD-TS (Sengupta_Research): Decoupled Cyber-Physical Attack Inversion via Causal Neural Surrogates and Box-Constrained Multi-Order Trend Filtering

**Repository:** `https://github.com/sjsu-micosys-lab/LAD-TS.git`  
**Local Path:** `C:\Users\hifia\Projects\Sengupta_Research`  
**License:** MIT (`LICENSE`)  
**Research Context:** Conducted under the **MicoSys Lab at SJSU** ([https://sites.google.com/view/micosyslab/](https://sites.google.com/view/micosyslab/)) and supported by the **NAIRR Pilot Startup Grant** (`NAIRR260371`), with model training and large-scale benchmark sweeps primarily executed on the **Vista Supercomputer at TACC** (Texas Advanced Computing Center, Grace-Grace `gg` CPU and Grace-Hopper `gh` H200 GPU partitions).

---

## 1. Executive Summary & Problem Framing

Industrial Cyber-Physical Systems (CPS)—such as municipal water treatment plants, multi-pressure water distribution networks, and hardware-in-the-loop industrial testbeds—rely on continuous sensor telemetry to drive automated control loops (PLCs, SCADA, and RTUs). Under an additive sensor spoofing attack, an adversary injects a time-varying perturbation $\delta_t \in \mathbb{R}$ onto the true unobserved physical state $x_t \in \mathbb{R}$:

$$y_t = x_t + \delta_t$$

where $y_t$ is the compromised measurement observed by the control system, and $\delta_t = 0$ during nominal, uncorrupted operation.

### The Identifiability & Contamination Problem
Disentangling $x_t$ from $\delta_t$ given only the observed scalar series $y_t$ is fundamentally non-identifiable without structural priors: any arbitrary decomposition $y_t = (x_t - c_t) + (\delta_t + c_t)$ yields the exact same observation. Furthermore, standard causal estimators—such as Persistence ($\hat{x}_t = y_{t-1}$) or Seasonal Naive ($\hat{x}_t = y_{t-S}$)—fail catastrophically under sustained spoofing. Because they condition on the target sensor's own historical measurements $y_{t-1}$, adversarial perturbations directly contaminate their internal autoregressive state, inducing severe divergence (e.g., Persistence median NRMSE `0.8616` on BATADAL, `1.1245` on SWaT, and `1.4802` on WADI).

### Core Architectural Solution: Decoupled Inversion
`LAD-TS` (`Sengupta_Research`) resolves both non-identifiability and autoregressive state contamination through a two-stage decoupled inversion pipeline:

1. **Physical Decoupling via Causal Neural Surrogates (`CausalTCN`)**: Instead of forecasting $x_t$ from its own potentially compromised history $y_{<t}$, a dilated causal Temporal Convolutional Network (`CausalTCN` in `src/models/base.py`) predicts the nominal physical state $\hat{x}_{\text{surr}, t} = f_\theta(z_{t-W:t-1})$ strictly from **uncompromised companion channels** $z_t \in \mathbb{R}^d$ (downstream flow meters, adjacent pressure transducers, pump/valve actuator states) over a historical context window $W$. Because $y_t$ is excluded from $f_\theta$'s input, $\hat{x}_{\text{surr}, t}$ remains immune to target-channel spoofing, with empirical nominal tracking error characterized by residual variance $\sigma_\epsilon^2 = \mathbb{E}[(x_t - \hat{x}_{\text{surr}, t})^2]$.
2. **Box-Constrained Multi-Order Trend Filtering (`MultiOrderTrendFilterEstimator` / `CausalMultiOrderTrendFilterEstimator`)**: Given the surrogate residual $r = y - \hat{x}_{\text{surr}}$, the latent attack trajectory $\hat{\delta}$ is recovered by solving a penalized Maximum A Posteriori (MAP) convex optimization problem that combines $\ell_1$ sparsity ($\lambda_0 \|\delta\|_1$), first-order total variation ($\lambda_1 \|\mathbf{D}^{(1)}\delta\|_1$), and second-order trend filtering ($\lambda_2 \|\mathbf{D}^{(2)}\delta\|_1$), subject to hard physical box envelope constraints $y - \delta \in [x_{\min}, x_{\max}]$. The program is solved via a specialized Alternating Direction Method of Multipliers (ADMM) algorithm with cached $\mathcal{O}(T)$ banded pentadiagonal Cholesky factorizations (`scipy.linalg.cholesky_banded`).

### Verified Scope & Empirical Impact
Across three critical infrastructure testbeds—**BATADAL** (43 channels, target `L_T1`), **SWaT** (51 channels, target `LIT101`), and **WADI** (122 channels, target `1_LT_001_PV`)—the framework reduces median attack recovery NRMSE from `0.8616–1.4802` (causal persistence baseline) down to **`0.0381–0.0552`** across 5 canonical attack families (step, ramp, drift, square pulse, oscillating periodic), while maintaining **0.0% physical envelope violations** across all **3,150 evaluated scenarios** (150 canonical + 3,000 randomized stress-sweep scenarios) and **bitwise numerical determinism** ($|\Delta| = 0.00 \times 10^0$ across a 5-pass audit).

---

## 2. Architecture & Technical Stack

### System Architecture Diagram

```text
+-----------------------------------------------------------------------------+
|                        1. TELEMETRY INGESTION & SPLITS                      |
|  Parquet Stores: data/processed/{batadal,swat,wadi,hai}/{train,val,test}    |
|  Registry Dispatcher: src/data/registry.py (load_dataset, get_meta)         |
|  Target Sensor: y_t = x_t + delta_t    |  Companion Channels: z_t in R^d    |
+----------------------------------------+------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------+
|                     2. CAUSAL NEURAL SURROGATE (CausalTCN)                  |
|  src/models/base.py -> CausalTCN(in_channels, hidden=64, dilations=(1,2,4,8))|
|  Input: z_{t-W:t-1} (target channel y_t strictly excluded)                  |
|  Output: Nominal state estimate x_surr,t & calibration noise sigma_eps      |
|  Checkpoints: results/surrogates/vista_tcn_48h_150ep/tcn.pt (and swat/wadi) |
+----------------------------------------+------------------------------------+
                                         |
                                         v  Residual: r = y - x_surr
+-----------------------------------------------------------------------------+
|               3. MULTI-ORDER TREND FILTER (ADMM MAP SOLVER)                 |
|  src/inverse/estimators/multi_order_trend_filter.py                         |
|  Objective: 0.5*w_eps*||r - delta||_2^2 + lam0*||delta||_1                  |
|             + lam1*||D^1 delta||_1 + lam2*||D^2 delta||_1                   |
|  Constraint: x_min <= y - delta <= x_max (Physical Box Envelope)            |
|  Solver: ADMM with cached O(T) banded pentadiagonal Cholesky factorization  |
+----------------------------------------+------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------+
|                    4. CERTIFIED RECOVERY & EVALUATION                       |
|  Outputs: Estimated Attack delta_hat  |  Clean State x_hat = y - delta_hat  |
|  Metrics (src/evaluation/): NRMSE, Sign Accuracy, Support F1, Box Violations|
|  Audits: 5-pass Bitwise Determinism (|Delta|=0.0), 3,150-scenario sweeps    |
+-----------------------------------------------------------------------------+
```

### Repository Directory Layout

| Directory / File | Responsibility |
| :--- | :--- |
| `src/config.py` | Central configuration resolving dataset paths, HPC parameters, and environment overrides. |
| `src/data/` | Modular Parquet loaders (`batadal_loader.py`, `swat_loader.py`, `wadi_loader.py`, `hai_store_loader.py`), raw `hai_loader.py`, `synthetic.py` (`SensorDataGenerator`), `surrogate_loaders.py`, and `registry.py`. |
| `src/models/` | Neural surrogate architectures: `base.py` (`BasePlantSurrogate`, `CausalConv1dBlock`, `CausalTCN`), `lstm_forecaster.py`, `patch_tst.py`. |
| `src/attacks/` | Synthetic attack injection engines: `additive.py` (declared additive attacks with exact delta and support masks) and `massive_generator.py` (5-family scenario generator). |
| `src/inverse/` | Core inverse problem library: `estimators/multi_order_trend_filter.py`, `estimators/causal_step_map.py`, `estimators/step_map.py`, `channel_constraints.py`, `harness.py`, `identifiability.py`, `statistical_modeling.py`. |
| `src/detection/` | Baseline anomaly detectors: `base.py` (`BaseDeltaEstimator` / `BaseDetector`) and `cusum.py` (`CUSUMDetector`). |
| `src/evaluation/` | Metrics and recovery harnesses: `metrics.py`, `attack_metrics.py`, `injected_recovery.py`, `cusum_experiment.py`. |
| `scripts/` | CLI entry points for training (`train_surrogate.py`, `train_surrogates_vista.py`), benchmarking (`run_attack_family_benchmark.py`, `run_surrogate_eval.py`, `run_sealed_final_benchmark.py`), and audits (`test_batadal_determinism.py`, `validate_processed.py`). |
| `configs/` | YAML experiment and dataset configuration specifications (`default.yaml`, etc.). |
| `data/processed/` | Deterministic Parquet stores (`train.parquet`, `val.parquet`, `test.parquet`, `meta.json`) for BATADAL, SWaT, WADI, and HAI. |
| `results/` | Saved surrogate checkpoints (`vista_tcn_48h_150ep/`, `wadi_tcn/`, etc.), evaluation JSONs/CSVs (`surrogate_eval/`), determinism audit (`determinism_audit/`), and diagnostic plots. |
| `tests/` | Contract test suite (`tests/spec/` locked TDD contracts + `tests/test_processed_data.py`). |
| `docs/` | Architecture specs (`docs/architecture/`), formal NAIRR/milestone reports (`docs/reports/`), HPC usage guides (`docs/operations/`), and archived proposals (`docs/archive/`). |

### Technical Stack & Dependencies (`pyproject.toml`)
- **Runtime:** Python `>=3.11` (tested on Python 3.11 / 3.12 / 3.13; `typing` throughout, synchronous execution).
- **Numeric & Scientific:** `numpy>=2.4.6`, `scipy>=1.17.1` (banded Cholesky `scipy.linalg.cholesky_banded` and `cho_solve_banded`), `pandas>=3.0.5`, `pyarrow` (Parquet I/O).
- **Deep Learning:** `torch>=2.0` (PyTorch 2.5+ / 2.13+cu132 on TACC Vista; `OneCycleLR` scheduler, `AdamW`, `SiLU` activations).
- **Visualization & Progress:** `matplotlib>=3.11.1`, `tqdm>=4.70.1`.
- **Testing:** `pytest>=9.1.1` (`pytest.ini` configures `pythonpath = . src` and `testpaths = tests`).
- **HPC Environment:** TACC Vista (`gg` Grace-Grace CPU and `gh` Grace-Hopper H200 GPU partitions) via Slurm, Lmod, and `torchrun`/`ibrun`.

---

## 3. End-to-End Execution Pipeline & Data Flow

1. **Deterministic Data Staging (`src/data/registry.py` & `scripts/validate_processed.py`)**
   - Raw industrial datasets (BATADAL, SWaT, WADI, HAI-20.07) are preprocessed into standardized Parquet stores under `data/processed/<dataset>/{train,val,test}.parquet` alongside `meta.json`.
   - `load_dataset(name)` dispatches to the dataset-specific loader, returning temporally ordered splits with z-score normalization statistics derived strictly from the training split.
   - `scripts/validate_processed.py` enforces 44 schema, monotonicity, timestamp, and label integrity checks across all four stores.

2. **Physical Constraint Extraction (`src/inverse/channel_constraints.py`)**
   - `ChannelConstraintManifest` records physical operating bounds $[x_{\min}, x_{\max}]$ for each target sensor in original engineering units (e.g., BATADAL `L_T1` bounds `[0.3201, 4.8713]` m).
   - These bounds are propagated directly into the ADMM solver to enforce $y_t - \delta_t \in [x_{\min}, x_{\max}]$.

3. **Causal Neural Surrogate Training (`scripts/train_surrogates_vista.py` & `src/models/base.py`)**
   - For a given target sensor (e.g., `L_T1`, `LIT101`, `1_LT_001_PV`), the target channel is excluded from the input feature matrix.
   - `CausalTCN` ingests sliding context windows $z_{t-W:t-1}$ of uncompromised companion channels.
   - Training uses `OneCycleLR` (default 150 epochs, early stopping patience 10, batch size 32, feature std floored at `1e-3` and normalized features clipped to `[-10, 10]` for WADI numerical stability).
   - Calibration on the validation split yields the empirical surrogate residual standard deviation $\sigma_\epsilon$, which sets the data-fidelity weight $w_\epsilon = 1 / \sigma_\epsilon^2$.

4. **Synthetic Attack Injection (`src/attacks/additive.py` & `src/attacks/massive_generator.py`)**
   - Clean test telemetry $x_t$ is perturbed by analytical additive attacks $\delta_t$ across 5 canonical families: **Step**, **Ramp**, **Drift**, **Square Pulse**, and **Oscillating Periodic** (amplitudes $0.5\sigma$ to $3.0\sigma$, durations 6 to 96 hours).
   - The injection engine returns observed telemetry $y_t = x_t + \delta_t$, exact ground-truth $\delta_t$ in original units, and explicit binary support masks.

5. **Decoupled ADMM Inversion (`src/inverse/estimators/multi_order_trend_filter.py`)**
   - `CausalTCN` computes $\hat{x}_{\text{surr}, t}$ in mini-batches (preventing OOM on long sequences like WADI's 249,371 steps).
   - The residual $r = y - \hat{x}_{\text{surr}}$ is passed to `MultiOrderTrendFilterEstimator` (offline/batch) or `CausalMultiOrderTrendFilterEstimator` (rolling causal window).
   - ADMM iteratively solves for $\hat{\delta}$ and projects $\hat{x} = y - \hat{\delta}$ onto $[x_{\min}, x_{\max}]$.

6. **Evaluation & Audit (`src/evaluation/` & `scripts/test_batadal_determinism.py`)**
   - Evaluates $\hat{\delta}$ against ground-truth $\delta$ using **Delta NRMSE**, **Sign Accuracy**, **Support F1**, **90% Coverage**, and **Physical Envelope Violations**.
   - Outputs structured `summary.json`, `summary.csv`, and `scenarios.parquet` artifacts under `results/`.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 `CausalTCN` (`src/models/base.py`)
`CausalTCN` inherits from `BasePlantSurrogate` and is composed of stacked `CausalConv1dBlock` residual modules:
- **Causal Padding:** Each 1D convolution with kernel size $K$ and dilation $d$ applies left-only zero padding `F.pad(x, (self.pad, 0))` where `pad = (kernel_size - 1) * dilation`, guaranteeing zero future leakage.
- **Residual Block Structure:** Each `CausalConv1dBlock` executes `Conv1d -> Norm -> SiLU -> Dropout -> Conv1d -> Norm -> Dropout` plus a residual skip connection (with $1\times 1$ projection when `in_channels != out_channels`).
- **Default Configuration:** `hidden_channels=64`, `dilations=(1, 2, 4, 8)`, `kernel_size=3`, `dropout=0.1`.
- **Receptive Field:** Calculated analytically via `get_receptive_field()` as $1 + 2 \sum_{d \in \text{dilations}} (K - 1) d$. For default `(1, 2, 4, 8)` and `K=3`, the receptive field is $1 + 2 \times 2 \times 15 = 61$ steps.
- **Prediction Head:** Extracts the final causal representation `h[:, :, -1]` and maps it through `Linear(64, 32) -> SiLU -> Linear(32, 1)`.

### 4.2 Multi-Order Trend Filtering & Banded ADMM Solver (`src/inverse/estimators/multi_order_trend_filter.py`)
The MOTF estimator solves:

$$\min_{\delta \in \mathbb{R}^T} \;\; \frac{w_\epsilon}{2} \| y - \hat{x}_{\text{surr}} - \delta \|_2^2 + \lambda_0 \|\delta\|_1 + \lambda_1 \|\mathbf{D}^{(1)}\delta\|_1 + \lambda_2 \|\mathbf{D}^{(2)}\delta\|_1 \quad \text{s.t.} \quad y - x_{\max} \le \delta \le y - x_{\min}$$

where $w_\epsilon = 1/\sigma_\epsilon^2$, $\mathbf{D}^{(1)}$ is the first-order discrete difference operator (capturing piecewise-constant steps and square pulses), and $\mathbf{D}^{(2)}$ is the second-order discrete difference operator (capturing piecewise-linear ramps and continuous drift without staircasing).

**Key Engineering Optimizations:**
- **Banded Pentadiagonal Cholesky Factorization (`_build_pentadiagonal_cholesky`):** Introducing ADMM split variables $v_0 = \delta$, $v_1 = \mathbf{D}^{(1)}\delta$, and $v_2 = \mathbf{D}^{(2)}\delta$ yields a symmetric positive-definite linear system with bandwidth 2 (pentadiagonal). Instead of dense $\mathcal{O}(T^3)$ inversion, the solver constructs the 3-band upper/lower storage `ab` of shape `(3, n)` and factorizes it once per window length via `scipy.linalg.cholesky_banded(ab, lower=True)`.
- **Factorization Caching:** Both `MultiOrderTrendFilterEstimator` and `CausalMultiOrderTrendFilterEstimator` cache `(cb, lower)` keyed by `window_len`, reducing per-iteration ADMM linear solves to $\mathcal{O}(T)$ back-substitution (`scipy.linalg.cho_solve_banded`).
- **Proximal & Box Updates:** $\ell_1$, $\mathbf{D}^{(1)}$, and $\mathbf{D}^{(2)}$ subproblems reduce to element-wise soft-thresholding `_soft_threshold(x, threshold)`, while physical box constraints are enforced via exact clipping $\Pi_{[y - x_{\max}, y - x_{\min}]}(\delta)$.

### 4.3 Baseline & Legacy Estimators
- **`CUSUMDetector` (`src/detection/cusum.py`):** One-sided upper CUSUM (`mu0, k, h, reset_after_detection=True`) inheriting from `BaseDetector` (`update(y)`, `reset()`). Used as the B1 detection baseline.
- **`CausalStepMapEstimator` (`src/inverse/estimators/causal_step_map.py`) & `StepMapEstimator` (`step_map.py`):** Earlier TV + $\ell_1$ ($\lambda_2 = 0$) ADMM solvers using tridiagonal Cholesky factorizations, superseded by MOTF for ramp/drift/periodic generalization.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Supported Critical Infrastructure Testbeds

| Testbed | Domain | Channels | Target Sensor | Evaluation Horizon |
| :--- | :--- | :---: | :--- | :---: |
| **BATADAL** | Municipal Water Distribution Network | 43 | `L_T1` (Tank 1) | 480 steps (20 days) |
| **SWaT** | 6-Stage Industrial Water Treatment | 51 | `LIT101` (Raw Water Tank) | 5,832 steps (16 hours) |
| **WADI** | Multi-Pressure Water Distribution Grid | 122 | `1_LT_001_PV` (Elevated Reservoir) | 249,371 steps (14 days) |

### 5.2 Surrogate Calibration & 5-Family Canonical Benchmark
Trained on TACC Vista (`gh` H200 GPUs) and cloud instances with `CausalTCN` (~100k parameters, `OneCycleLR`), surrogate residual standard deviations $\sigma_\epsilon$ compressed to **`0.0867 m`** (BATADAL `L_T1`), **`9.5677 mm`** (SWaT `LIT101`), and **`5.7187 mm`** (WADI `1_LT_001_PV`).

Across **50 canonical scenarios per testbed** (5 attack families: step, ramp, drift, square pulse, oscillating periodic; amplitudes $0.5\sigma$–$3.0\sigma$; durations 6–96 hours):

| Testbed | Target | Causal Persistence NRMSE | MOTF Median NRMSE | MOTF Mean NRMSE | Sign Accuracy | Box Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BATADAL** | `L_T1` | 0.8616 | **0.0418** (4.18%) | 0.0512 | 98.0% | **0 (0.0%)** |
| **SWaT** | `LIT101` | 1.1245 | **0.0381** (3.81%) | 0.0493 | 100.0% | **0 (0.0%)** |
| **WADI** | `1_LT_001_PV` | 1.4802 | **0.0552** (5.52%) | 0.0725 | 96.0% | **0 (0.0%)** |

### 5.3 High-Throughput Stress Sweeps & Determinism Audit
- **3,000-Scenario Stress Sweeps (1,000 per testbed):** BATADAL achieved Median NRMSE `0.1420` (Mean `0.1688`), with **0 (0.0%) physical box violations** across all 3,000 randomized scenarios (3,150 total scenarios including canonical benchmarks).
- **5-Pass Bitwise Determinism Audit (`results/determinism_audit/summary.json`):** Executed on BATADAL `L_T1` (`480` rows, `vista_tcn_48h_150ep/tcn.pt`, CPU) across 5 sequential passes:
  - `determinism_verified`: `true`
  - `is_strictly_bitwise_zero`: `true`
  - `global_max_metric_diff`: `0.0`
  - `global_max_vector_diff`: `0.0`
  - `surrogate_inter_pass_diff`: `0.0`
  - `total_audit_runtime_seconds`: `323.40` s
- **Contract & Data Validation Gates:** `tests/spec/` locked TDD contract tests and `tests/test_processed_data.py` validate dataset schemas, temporal monotonicity, analytical injection ground-truth arithmetic, and ADMM solver invariants; `scripts/validate_processed.py` enforces 44 store integrity checks.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

| Failure Mode / Trade-off | Root Cause | Implemented Countermeasure |
| :--- | :--- | :--- |
| **Autoregressive Contamination** | Causal filters conditioning on $y_{<t}$ diverge when $y_t$ is spoofed. | `CausalTCN` strictly excludes the target channel from its input, conditioning only on uncompromised companion channels $z_{t-W:t-1}$. |
| **Staircasing vs. Edge Blurring** | Pure $\ell_1$ TV ($\mathbf{D}^{(1)}$) staircases linear ramps; pure $\mathbf{D}^{(2)}$ blurs sharp step edges. | Multi-Order Trend Filtering combines $\lambda_0 \|\delta\|_1 + \lambda_1 \|\mathbf{D}^{(1)}\delta\|_1 + \lambda_2 \|\mathbf{D}^{(2)}\delta\|_1$ to handle both sharp steps and smooth ramps/drift. |
| **WADI Feature Scale Instability** | Near-constant channels in 122-dim WADI telemetry cause division-by-zero or exploding gradients during z-score normalization. | `feature_std` is floored at `1e-3` and normalized features are clipped to `[-10, 10]` (commit `b150623`). |
| **Long-Sequence Inference OOM** | Running `CausalTCN` over 249,371 WADI steps in a single forward pass exhausts GPU/CPU memory. | Mini-batch surrogate inference (`batch_size=32`) and explicit `torch.cuda.empty_cache()` post-validation (commits `bb2c551`, `e9098bc`). |
| **ADMM $\mathcal{O}(T^3)$ Bottleneck** | Naive dense matrix inversion inside ADMM loops scales cubically with window length $T$. | Exploits pentadiagonal structure via `scipy.linalg.cholesky_banded` with per-window-length caching, achieving $\mathcal{O}(T)$ per-iteration solves. |
| **Float32 Ground-Truth Drift** | Legacy float32 round-trip injection arithmetic introduced small-magnitude ground-truth discrepancies. | Analytical original-unit delta arithmetic with explicit binary support masks (`src/attacks/additive.py`, `src/evaluation/attack_metrics.py`). |
