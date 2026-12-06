# Humark: Empirical Human-vs-AI Multimodal Vision Benchmark Platform & Statistical Evaluation Harness

**Repository:** `https://github.com/AdityaHegde712/Humark.git`

---

## 1. Executive Summary & Problem Framing

### 1.1 The Evaluation Gap in Multimodal Vision Benchmarks
Frontier multimodal vision-language models (VLMs) routinely achieve high scores on static academic benchmarks (image captioning, OCR, object detection, and visual question answering). However, academic benchmarks rarely measure **perceptual audience intuition**: the ability to predict how real human viewers behave when presented with competing visual stimuli in high-volume, attention-scarce feeds.

Evaluating human-vs-AI performance in behavioral domains such as **YouTube Thumbnail A/B Testing** introduces four systemic engineering challenges:
1. **Noisy Ground Truth**: Creator A/B tests with small impression counts (e.g., $N = 400$ per variant) frequently declare winners based on random variance rather than true perceptual lift. Training or benchmarking against statistically underpowered labels rewards noise memorization.
2. **Small-Sample Illusion in Human Testing**: Interactive human evaluation sessions must stay short (10–30 trials) to prevent fatigue. Naive binomial accuracy reporting (e.g., `8/10 = 80%`) and Wald normal approximation confidence intervals collapse to zero width at 100% accuracy or overflow above 100% at $n \le 30$.
3. **Inference Latency & Reproducibility Drift**: Calling external multimodal APIs on-the-fly during interactive gameplay introduces 1–5 second tail latencies, rate-limit failures, and non-deterministic prompt drift across participants.
4. **Zero-Friction Guest Integrity**: Requiring account creation kills top-of-funnel participation, whereas purely client-side state allows trivial attempt tampering, duplicate submissions, and post-hoc score manipulation.

### 1.2 Core System Hypothesis & Technical Objective
**Humark** (`v0.1.0`) is an empirical human-vs-AI benchmark platform and evaluation harness built to test whether human perceptual intuition outperforms frontier multimodal vision models on statistically verified YouTube thumbnail A/B split tests.

The platform enforces five architectural invariants:
- **Non-Bypassable Statistical Ingestion Gate**: Every challenge must pass a two-tailed two-proportion pooled z-test ($p < 0.05$) with at least $N \ge 20,000$ impressions per variant before entering the database.
- **Zero-Leakage Public Projection**: Active challenge payloads (`ChallengePublic`) strictly strip impressions, clicks, CTRs, `winning_variant`, `z_score`, and `p_value` until the server records an immutable `SessionAttempt`.
- **Decoupled Pre-Computed & Live Model Harness**: Deterministic mock baselines (`mock-frontier-v1`, `mock-compact-v1`, `mock-heuristic-v1`) and live OpenRouter vision models (`google/gemini-2.0-flash-exp:free`, `meta-llama/llama-3.2-11b-vision-instruct:free`, `openai/gpt-4o-mini`) run offline or via CLI against a pinned `v1.0.0` prompt, persisting `ModelPrediction` and `EvalRun` records for sub-10ms gameplay lookups.
- **3-Round Verification State Machine**: Participants progress through 3 rounds of 10 unseen challenges ($N = 30$ total). Achieving $\ge 22/30$ correct ($73.33\% > 70\%$ threshold) mints a `VerificationAuditLog` with a deterministic SHA-256 digest.
- **Empirical Population Contextualization**: Participant accuracy is contextualized via exact 95% Wilson score confidence intervals, a Gaussian percentile curve benchmarked against the WONO 7,030-participant empirical distribution ($\mu = 52.8\%$, $\sigma = 9.4\%$, Frontier AI $= 75.0\%$), and a 4-motif failure-mode breakdown (`face_emotion`, `curiosity_gap`, `text_contrast`, `visual_complexity`).

### 1.3 Runtime Topology & Intended Users
- **Primary Operators**: Human evaluators testing perceptual intuition in a zero-signup dark-minimal (`#121212`) SPA, and ML/eval engineers running batch model evaluations via the `app.eval.runner` CLI.
- **Deployment Modes**:
  - *Containerized Stack (`docker-compose.yml`)*: PostgreSQL 16 Alpine (`humark-db`, host `5433 -> 5432`), FastAPI + Uvicorn (`humark-backend`, host `8001 -> 8000`), and Vite React dev server (`humark-frontend`, `5173 -> 5173`) with `/api` and `/static` reverse proxying.
  - *Local / Test Mode*: Automatic fallback to file-based SQLite (`sqlite:///./humark.db`) or in-memory SQLite (`sqlite:///:memory:` with `StaticPool`) with zero external API keys required.

---

## 2. Architecture & Technical Stack

### 2.1 System Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                        React 18 + TypeScript + Vite SPA                           |
|  - Dark Minimal Theme (#121212 / #18181b) & Lucide Icons                          |
|  - ChallengeCard: Spatial Hotkeys (ArrowLeft/A, ArrowRight/B) + Perf Timer        |
|  - ReceiptModal: CTR Proof, Z-Score/p-Value Audit & Model CoT Inspector           |
|  - Scorecard: 95% Wilson CI, WONO Bell Curve SVG, Model Dropdown, Motif Breakdown |
|  - CredentialCardModal: Self-Contained 960x620 SVG Certificate Export             |
+-----------------------------------------+-----------------------------------------+
                                          |
                 REST / JSON (X-Session-ID Header + humark_session_id Cookie)
                 Vite Proxy: /api -> backend:8000 | /static -> backend:8000
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                       FastAPI Backend Service (app/main.py)                       |
|                                                                                   |
|  +------------------------+  +------------------------+  +---------------------+  |
|  |   Session & Game API   |  |  Verification & Audit  |  |  Admin Ingest API   |  |
|  | - POST /api/sessions   |  | - POST /advance-round  |  | - POST /api/admin/  |  |
|  | - POST /sessions/reset |  | - GET /verification    |  |   ingest            |  |
|  | - GET  /challenges/next|  | - POST /verification/  |  +----------+----------+  |
|  | - POST /.../attempt    |  |   evaluate             |             |             |
|  +-----------+------------+  +-----------+------------+             v             |
|              |                           |               +---------------------+  |
|              v                           v               |  Significance Gate  |  |
|  +----------------------------------------------------+  |  (core/stats.py)    |  |
|  |              Core Domain Services                  |  |  - N >= 20,000      |  |
|  |  - core/game.py: Unseen SQL filter, 10/round cap   |  |  - Two-prop z-test  |  |
|  |  - core/verification.py: 30-item >=22/30 SHA-256   |  |  - p < 0.05         |  |
|  |  - core/scoring.py: Scorecard & head-to-head       |  +---------------------+  |
|  |  - core/percentile.py: WONO N=7,030 Gaussian CDF   |                           |
|  |  - core/motif_analysis.py: 4-motif delta engine    |                           |
|  +-------------------------+--------------------------+                           |
+----------------------------|------------------------------------------------------+
                             |
                             v
+-----------------------------------------------------------------------------------+
|               SQLAlchemy 2.0 ORM (PostgreSQL 16 / SQLite Fallback)                |
|  - challenges (A/B metrics, z_score, p_value, primary_motif, provenance_source)   |
|  - model_predictions (pre-computed mock & OpenRouter live predictions + CoT)      |
|  - game_sessions & session_attempts (UniqueConstraint(session_id, challenge_id))  |
|  - verification_audit_logs (SHA-256 digest over sorted session attempts)          |
|  - eval_runs (aggregate accuracy, tokens, cost_usd, avg_latency_ms per batch)     |
+-----------------------------------------------------------------------------------+
                             ^
                             |  Offline / CLI Evaluation (python -m app.eval.runner)
+----------------------------|------------------------------------------------------+
|                       Model Evaluation Harness (app/eval/)                        |
|  - prompts.py: Pinned PROMPT_VERSION = "v1.0.0" + JSON output contract            |
|  - mock_models.py: Deterministic SHA-256 baselines (Frontier/Compact/Heuristic)   |
|  - openrouter_adapter.py: httpx Vision Client -> openrouter.ai/api/v1/chat/...    |
+-----------------------------------------------------------------------------------+
```

### 2.2 Repository Directory Layout

```text
Humark/
├── .env.example                       # Environment template (DB URLs, ports, OpenRouter key)
├── CODEBASE.md                        # Repository codebase reference
├── README.md                          # 4-stage visual walkthrough and architecture overview
├── docker-compose.yml                 # 3-service stack: db (pg16), backend (8001), frontend (5173)
├── pytest.ini                         # Pytest config (asyncio_mode=auto, pythonpath=backend)
├── docs/
│   ├── BUGLOG.md                      # Confirmed behavioral defects B-001 through B-004
│   └── LESSONS.md                     # Principal engineering lessons (Wilson CI, Z-test, etc.)
├── backend/
│   ├── Dockerfile                     # Python backend container image
│   ├── pyproject.toml                 # Backend project metadata
│   ├── requirements.txt               # 14 pinned Python dependencies
│   ├── data/
│   │   └── seed_challenges.json       # 36 curated A/B thumbnail challenges (18 A / 18 B winners)
│   └── app/
│       ├── main.py                    # FastAPI app, lifespan auto-seed, CORS, /static mount
│       ├── api/                       # HTTP routers: admin, challenges, scorecard, sessions, verification
│       ├── core/                      # Domain engines: config, game, ingestion, motif_analysis, percentile, scoring, stats, verification
│       ├── db/                        # SQLAlchemy declarative Base, engine resolution, lightweight migration
│       ├── eval/                      # Evaluation harness: prompts, mock_models, openrouter_adapter, runner CLI
│       ├── models/                    # ORM tables: Challenge, ModelPrediction, GameSession, SessionAttempt, EvalRun, VerificationAuditLog
│       ├── schemas/                   # Pydantic v2 contracts: challenge, scorecard, session, verification
│       ├── scripts/                   # generate_assets.py (72 SVGs + seed JSON), seed.py (CLI + auto_seed_if_empty)
│       └── static/thumbnails/         # 72 SVG thumbnail assets (challenge_01_a.svg .. challenge_36_b.svg)
├── frontend/
│   ├── Dockerfile                     # Node/Vite frontend container image
│   ├── index.html                     # SPA entrypoint
│   ├── package.json                   # React 18.3, Vite 6.1, Tailwind 3.4, Lucide 0.475
│   ├── tailwind.config.js             # Tailwind CSS configuration
│   ├── tsconfig.json                  # TypeScript strict configuration
│   ├── vite.config.ts                 # Vite dev server + /api & /static proxy rules
│   └── src/
│       ├── App.tsx                    # Root component rendering GamePage
│       ├── api/
│       │   ├── client.ts              # HumarkApiClient (localStorage + X-Session-ID + reset cookie cleanup)
│       │   └── types.ts               # Strongly typed API DTOs
│       ├── components/                # 11 UI components (LandingHero, Header, ChallengeCard, ReceiptModal, Scorecard, etc.)
│       └── pages/
│           └── GamePage.tsx           # Primary state machine orchestrating gameplay, receipts, rounds, and scorecard
└── tests/
    ├── conftest.py                    # Shared test fixtures
    ├── test_health.py                 # Healthcheck and CORS verification (2 tests)
    ├── integration/
    │   ├── test_e2e_gameplay.py       # Full 30-attempt, 3-round, reset, and verification E2E test (1 test)
    │   └── test_live_eval_integration.py # Mocked OpenRouter runner, CLI, and scorecard comparator tests (7 tests)
    └── spec/                          # 85 unit/API spec tests across 8 modules
```

### 2.3 Complete Technology & Dependency Breakdown
- **Backend Runtime**: Python 3.11+, FastAPI (`>=0.115.0`), Uvicorn (`>=0.30.0`), Pydantic (`>=2.8.0`), Pydantic Settings (`>=2.4.0`).
- **Database & Drivers**: SQLAlchemy (`>=2.0.30`), `asyncpg` (`>=0.29.0`), `psycopg[binary]` (`>=3.2.0`), `psycopg2-binary` (`>=2.9.9`), PostgreSQL 16 Alpine (`postgres:16-alpine`), SQLite 3 (local/test fallback).
- **Scientific & HTTP Libraries**: SciPy (`>=1.13.0`) for `scipy.stats.norm.sf` and `scipy.stats.norm.ppf`, NumPy (`>=1.26.0`), `httpx` (`>=0.27.0`), `python-dotenv` (`>=1.0.1`).
- **Frontend Stack**: React (`^18.3.1`), React DOM (`^18.3.1`), TypeScript (`~5.7.2`), Vite (`^6.1.0`), Tailwind CSS (`^3.4.17`), PostCSS (`^8.5.2`), Autoprefixer (`^10.4.20`), Lucide React (`^0.475.0`).
- **Testing Infrastructure**: `pytest` (`>=8.2.0`), `pytest-asyncio` (`>=0.23.0`) with `asyncio_mode = auto`.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Challenge Ingestion & Pre-Computation Pipeline
1. **Startup / CLI Seed**: On FastAPI startup (`lifespan` in `backend/app/main.py`), `init_db()` creates all SQLAlchemy tables and runs an idempotent `ALTER TABLE challenges ADD COLUMN primary_motif` migration for legacy SQLite files. If `AUTO_SEED` is truthy (`true` by default) and `Challenge` count is `0`, `auto_seed_if_empty()` loads `backend/data/seed_challenges.json`.
2. **Batch Ingestion (`ingest_batch` -> `ingest_challenge_item`)**:
   - Validates `provenance_source` is non-empty and parses `ChallengeCreate` (enforcing `clicks_a <= impressions_a`, `clicks_b <= impressions_b`).
   - Invokes `validate_significance_gate()` (`N >= 20,000` per variant, `p < 0.05` two-tailed pooled z-test). Rejects invalid items with structured `IngestionSummary` diagnostics.
   - Computes `ctr_a`, `ctr_b`, `winning_variant` (`"A"` if `ctr_a > ctr_b` else `"B"`), `z_score`, and `p_value`, then upserts into `challenges`.
3. **Baseline Pre-Computation (`run_baselines_for_all_challenges`)**: Iterates active challenges and runs `DEFAULT_BASELINE_MODELS` (`mock-frontier-v1`, `mock-compact-v1`, `mock-heuristic-v1`) idempotently keyed by `(challenge_id, model_name, prompt_version)`, persisting `ModelPrediction` rows and aggregate `EvalRun` records.

### 3.2 Interactive Gameplay & Verification State Flow
1. **Landing & Zero-Signup Session Initialization**:
   - `GamePage.tsx` checks URL query params (`?session=<id>` enters read-only Shared Scorecard mode without mutating the visitor's active session; `?view=scorecard` jumps to scorecard).
   - Otherwise, `apiClient.initSession()` sends `POST /api/sessions` with any existing `X-Session-ID` header or `humark_session_id` cookie. The backend calls `get_or_create_session()`, returning a UUID `GameSession` and setting both the `X-Session-ID` response header and `humark_session_id` cookie (`max_age=30 days`, `SameSite=Lax`, `httponly=False`).
   - New visitors (`total_attempts === 0`) see `LandingHero.tsx` (with an interactive 2-card mini preview) until clicking `"Start Round 1 Calibration (~30s)"`.
2. **Unseen Challenge Selection (`GET /api/challenges/next`)**:
   - `get_next_unseen_challenge()` counts `SessionAttempt` rows for `(session_id, current_round)`. If `>= 10`, it transitions `session.status = "round_completed"` and returns `round_completed: true`.
   - Otherwise, it queries `Challenge` where `is_active = True` and `id NOT IN (SELECT challenge_id FROM session_attempts WHERE session_id = :sid)` ordered by `Challenge.id.asc()`.
   - Returns `ChallengePublic` (`id`, `title`, `category`, `thumbnail_a_url`, `thumbnail_b_url`), strictly concealing all ground-truth metrics.
3. **Decision Capture & Grading (`POST /api/challenges/{challenge_id}/attempt`)**:
   - `ChallengeCard.tsx` tracks decision latency with `performance.now()` (displaying a 50ms-ticking stopwatch) and listens for spatial hotkeys (`ArrowLeft` / `A` for A, `ArrowRight` / `B` for B).
   - `record_attempt()` validates variant (`A`/`B`), rejects duplicate attempts (`HTTP 409 Conflict` via `uq_session_challenge`), rejects attempts past the 10-item round cap (`HTTP 400`), grades `is_correct`, inserts `SessionAttempt`, transitions `session.status = "round_completed"` on the 10th item, and returns an `AttemptReceipt` containing ground truth CTRs, impressions, clicks, `z_score`, `p_value`, and pre-computed `model_predictions`.
4. **Receipt & Chain-of-Thought Inspection**:
   - `ReceiptModal.tsx` renders the outcome banner (`You beat X of Y AI models`), relative CTR lift percentage, side-by-side variant metrics, `ModelBadge` cards, and `PromptInspectorModal.tsx` (showing pinned `v1.0.0` system/user prompts, sentence-split CoT reasoning steps, latency, token count, cost, and raw JSON).
   - Pressing `Enter` or `Space` (suppressed when `PromptInspectorModal` is open) triggers `handleProceedNext()`.
5. **Round Progression & Tamper-Evident Verification**:
   - After item 10 of Rounds 1 or 2, `Scorecard.tsx` renders with a CTA to call `POST /api/sessions/advance-round`, incrementing `current_round` and resetting `status = "active"`.
   - Upon completing 30 attempts (Round 3), `calculate_session_scorecard()` automatically invokes `evaluate_verification()`, which checks `total_correct >= 22`, sets `session.status` to `"verified"` or `"failed"`, computes the deterministic SHA-256 `verification_hash`, persists `VerificationAuditLog`, and unlocks `CredentialCardModal.tsx` for standalone `960x620` SVG certificate download.
6. **Session Reset (`POST /api/sessions/reset`)**:
   - `apiClient.resetSession()` expires the `humark_session_id` cookie (`max-age=0`), clears `localStorage`, and calls `POST /api/sessions/reset`, which invokes `create_new_session(db)` unconditionally—preventing ambient cookie re-attachment (Bug `B-002`).

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Database Schema (`backend/app/models/`)
Humark defines six normalized SQLAlchemy 2.0 models using 36-character UUID string primary keys:

| Table | Model Class | Key Columns & Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `challenges` | `Challenge` | `id` (PK), `title`, `category` (idx), `primary_motif`, `thumbnail_a_url`, `thumbnail_b_url`, `impressions_a/b`, `clicks_a/b`, `ctr_a/b`, `winning_variant` (`"A"`/`"B"`), `z_score`, `p_value`, `provenance_source`, `is_active` (idx) | Ground-truth A/B tests validated by the significance gate. Cascades deletes to `model_predictions`. |
| `model_predictions` | `ModelPrediction` | `id` (PK), `challenge_id` (FK -> `challenges.id`, idx), `model_name` (idx), `model_version`, `predicted_variant`, `confidence`, `reasoning` (Text), `prompt_version`, `token_count`, `latency_ms`, `cost_usd` | Stores pre-computed mock and live OpenRouter predictions + telemetry. |
| `game_sessions` | `GameSession` | `id` (PK), `current_round` (default `1`), `status` (`"active"`, `"round_completed"`, `"verified"`, `"failed"`), `created_at`, `updated_at` | Tracks guest benchmark progression across 3 rounds. |
| `session_attempts` | `SessionAttempt` | `id` (PK), `session_id` (FK -> `game_sessions.id`), `challenge_id` (FK -> `challenges.id`), `round_number`, `selected_variant`, `is_correct`, `time_taken_ms`, `UniqueConstraint("session_id", "challenge_id", name="uq_session_challenge")` | Immutable per-challenge human decision log preventing repeat grading. |
| `verification_audit_logs` | `VerificationAuditLog` | `id` (PK), `session_id` (FK, `unique=True`), `completed_at`, `total_attempts`, `correct_attempts`, `cumulative_accuracy`, `is_verified`, `round_1_correct`, `round_2_correct`, `round_3_correct`, `verification_hash` (String 64) | Tamper-evident 30-item verification record. |
| `eval_runs` | `EvalRun` | `id` (PK), `model_name` (idx), `prompt_version`, `total_challenges`, `correct_count`, `accuracy`, `total_tokens`, `total_cost_usd`, `avg_latency_ms`, `created_at` | Aggregate telemetry per batch model evaluation run. |

### 4.2 Statistical Engine & Quality Gates (`backend/app/core/stats.py`)
1. **Two-Proportion Pooled Z-Test (`calculate_two_proportion_z_test`)**:
   - Validates `impressions > 0`, `clicks >= 0`, `clicks <= impressions`.
   - Computes $\text{CTR}_A = c_A / n_A$, $\text{CTR}_B = c_B / n_B$, and pooled proportion $\hat{p} = (c_A + c_B) / (n_A + n_B)$.
   - Handles degenerate boundaries (`pooled_p in (0.0, 1.0)` or `ctr_a == ctr_b`) by returning `z_score = 0.0`, `p_value = 1.0`.
   - Computes pooled standard error $SE = \sqrt{\hat{p}(1 - \hat{p})\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}$, $z = (\text{CTR}_A - \text{CTR}_B) / SE$, and two-tailed $p = 2 \cdot \text{norm.sf}(|z|)$.
2. **Hard Significance Gate (`validate_significance_gate`)**:
   - Enforces `impressions_a >= 20000`, `impressions_b >= 20000`, and `p_value < 0.05`.
   - Returns an immutable frozen `GateResult` with compound `rejection_reason` strings if either criterion fails.
3. **Wilson Score Confidence Interval (`calculate_wilson_score_interval`)**:
   - Computes exact 95% Wilson score bounds using $z = \Phi^{-1}(1 - \alpha/2)$:
     $$\tilde{p} = \frac{\hat{p} + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}, \quad \text{margin} = \frac{z}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}$$
   - Clamps `[lower, upper]` to `[0.0, 1.0]` and sets `sample_size_warning = (total < 30)`. At `total == 0`, returns `[0.0, 1.0]` with `center = 0.5`.

### 4.3 WONO Empirical Percentile Engine (`backend/app/core/percentile.py`)
Benchmarks participant accuracy against the WONO 7,030-participant empirical distribution:
- **Constants**: `HUMAN_BENCHMARK_MEAN = 0.528`, `HUMAN_BENCHMARK_STD = 0.094`, `FRONTIER_AI_ACCURACY = 0.750`, `TOP_2_PERCENT_THRESHOLD = 0.722`.
- **Calculation**: Computes $z = (\text{accuracy} - 0.528) / 0.094$, cumulative percentile $\Phi(z) \times 100$ via `math.erf`, clamped to `[0.1, 99.9]` (rounded to 1 decimal).
- **Tier Classification**:
  - `accuracy > 0.750`: `"Top 2% Elite Evaluator (Outperforming Frontier AI)"` (`beats_frontier_ai = True`)
  - `percentile >= 98.0`: `"Top 2% Human Tier (Nearing Frontier AI)"` (`is_top_2_percent = True`)
  - `percentile >= 70.0`: `"High Performer (Above Average Human Intuition)"`
  - `percentile >= 40.0`: `"Median Human Baseline"`
  - `< 40.0`: `"Calibration Tier"`
- **Curve Coordinates**: Generates `25` normalized `(x, y)` coordinates across `[0.20, 0.85]` where $y = \text{PDF}(x) / \text{PDF}(\mu)$, plus `user_point` and `frontier_point` for SVG rendering in `PercentileCurve.tsx`.

### 4.4 Visual Motif Failure-Mode Engine (`backend/app/core/motif_analysis.py`)
Aggregates human vs. `DEFAULT_FRONTIER_MODEL` (`"mock-frontier-v1"`) accuracy across four canonical motifs in `MOTIF_ORDER`:
- `face_emotion` (*Face & Emotion*)
- `curiosity_gap` (*Curiosity Gap*)
- `text_contrast` (*Text Contrast*)
- `visual_complexity` (*Visual Complexity*)

For each encountered motif, computes `accuracy_delta = round(user_accuracy - frontier_accuracy, 4)` and classifies `verdict` via `determine_motif_verdict()` with a $\pm 0.05$ margin:
- `delta > 0.05` $\rightarrow$ `"human_dominant"`
- `delta < -0.05` $\rightarrow$ `"ai_dominant"`
- `-0.05 <= delta <= 0.05` $\rightarrow$ `"parity"`

### 4.5 Verification State Machine & Tamper-Evident Digest (`backend/app/core/verification.py`)
- **Constants**: `ITEMS_PER_ROUND = 10`, `MAX_ROUNDS = 3`, `TOTAL_ITEMS = 30`, `VERIFICATION_THRESHOLD_CORRECT = 22` ($22/30 = 73.33\%$).
- **Round Advancement (`advance_round`)**: Verifies `round_attempts_count >= 10` (else `IncompleteRoundError` -> HTTP 400) and `current_round < 3` (else `MaxRoundsReachedError` -> HTTP 400), then increments `current_round` and sets `status = "active"`.
- **Audit Digest (`compute_verification_hash`)**: Sorts all session attempts by `(round_number, challenge_id)` and hashes the canonical payload:
  ```text
  HUMARK-VERIFY-V1:SESSION:{session_id}
  {round_number}|{challenge_id}|{selected_variant}|{is_correct}|{time_taken_ms}
  ```
  using `hashlib.sha256(...).hexdigest()`. Modifying any variant, correctness flag, challenge ID, round, or timing invalidates the 64-character hex digest.

### 4.6 Model Evaluation Harness (`backend/app/eval/`)
1. **Pinned Prompts (`prompts.py`)**: Pins `PROMPT_VERSION = "v1.0.0"` with a strict JSON output schema (`predicted_variant`, `confidence` in `[0.50, 1.00]`, `reasoning`).
2. **Deterministic Mock Models (`mock_models.py`)**:
   - `mock-frontier-v1`: `target_accuracy = 0.72`, `base_tokens = 850` ($\pm 40$), `base_latency_ms = 1100` ($\pm 80$), `cost_per_eval = $0.003`, confidence `0.72–0.92`.
   - `mock-compact-v1`: `target_accuracy = 0.61`, `base_tokens = 420` ($\pm 30$), `base_latency_ms = 350` ($\pm 40$), `cost_per_eval = $0.0006`, confidence `0.62–0.80`.
   - `mock-heuristic-v1`: `target_accuracy = 0.53`, `base_tokens = 150` ($\pm 20$), `base_latency_ms = 80` ($\pm 15$), `cost_per_eval = $0.0001`, confidence `0.53–0.63`.
   - Challenge difficulty is derived deterministically from `SHA-256(f"{challenge_id}:{PROMPT_VERSION}") % 1000 / 1000.0`; a model predicts `winning_variant` iff `challenge_difficulty < spec.target_accuracy`.
3. **Live OpenRouter Adapter (`openrouter_adapter.py`)**:
   - Sends multimodal chat completion requests (`text` + two `image_url` blocks) to `https://openrouter.ai/api/v1/chat/completions` via `httpx.Client(timeout=30.0)` with `response_format: {"type": "json_object"}`.
   - Parses strict JSON first, falling back to regex extraction for `predicted_variant`, `confidence`, and `reasoning` if a model emits non-JSON wrappers. Extracts `usage.total_tokens` and `x-openrouter-cost` header.
4. **Batch Runner CLI (`runner.py`)**:
   - `python -m app.eval.runner [--models m1,m2] [--live] [--limit N] [--dry-run]`.
   - `AVAILABLE_LIVE_MODELS` in `config.py`: `google/gemini-2.0-flash-exp:free`, `meta-llama/llama-3.2-11b-vision-instruct:free`, `openai/gpt-4o-mini`.

### 4.7 Complete Backend REST API Surface

| Method | Endpoint | Router | Request / Auth | Response / Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | `main.py` | None | `{"status": "ok", "service": "humark-api"}` (`200`) |
| `POST` | `/api/sessions` | `sessions.py` | Optional `X-Session-ID` or cookie | `GameSessionResponse` (`201`), sets header & cookie |
| `POST` | `/api/sessions/reset` | `sessions.py` | Ignores existing credentials | `GameSessionResponse` (`201`), mints fresh UUID session |
| `GET` | `/api/sessions/current` | `sessions.py` | Required `X-Session-ID` or cookie | `GameSessionResponse` (`200`), `401`, `404` |
| `GET` | `/api/challenges/next` | `challenges.py` | Optional `X-Session-ID` or cookie | `NextChallengeResponse` (`200`), auto-creates session if absent |
| `POST` | `/api/challenges/{id}/attempt` | `challenges.py` | `AttemptCreate` (`selected_variant`, `time_taken_ms`) | `AttemptReceipt` (`200`), `400` (round full), `404`, `409` (duplicate) |
| `POST` | `/api/sessions/advance-round` | `verification.py` | Header/cookie or `AdvanceRoundRequest` | `RoundAdvanceResponse` (`200`), `400`, `401`, `404` |
| `GET` | `/api/sessions/verification` | `verification.py` | Header/cookie or `?session_id=` | `VerificationStatusResponse` (`200`), `401`, `404` |
| `POST` | `/api/sessions/verification/evaluate` | `verification.py` | Header/cookie or `AdvanceRoundRequest` | `VerificationResult` (`200`), `400` (<30 attempts), `401`, `404` |
| `GET` | `/api/scorecard` | `scorecard.py` | Required `X-Session-ID` or cookie | `ScorecardResponse` (`200`), `401`, `404` |
| `GET` | `/api/scorecard/{session_id}` | `scorecard.py` | Public path param (no auth) | `ScorecardResponse` (`200`), `404` |
| `POST` | `/api/admin/ingest` | `admin.py` | `IngestionRequest` / list / dict | `IngestionSummary` (`200`) |

### 4.8 Frontend UI Architecture & Ergonomic Controls (`frontend/src/`)
- **Session & Transport (`api/client.ts`)**: `HumarkApiClient` intercepts `X-Session-ID` response headers, persists to `localStorage` (`humark_session_id`), and attaches `X-Session-ID` on every request.
- **Spatial Hotkeys (`ChallengeCard.tsx`)**: Binds `window` `keydown` to both `e.key` and `e.code` (`ArrowLeft`/`a`/`KeyA` for Option A, `ArrowRight`/`b`/`KeyB` for Option B), ignoring inputs/textareas and double-submissions.
- **Receipt & CoT Inspection (`ReceiptModal.tsx`, `PromptInspectorModal.tsx`)**: Displays `Enter`/`Space` advance shortcut (suppressed while `[aria-labelledby="prompt-inspector-title"]` is mounted) and a 3-tab modal (`cot`, `prompts`, `telemetry`) with clipboard copy buttons.
- **Scorecard & Visualizations (`Scorecard.tsx`, `PercentileCurve.tsx`, `MotifBreakdown.tsx`, `CredentialCardModal.tsx`)**:
  - Dynamic **Model Comparator** dropdown populated from `scorecard.available_models` and `scorecard.model_comparisons`.
  - `PercentileCurve.tsx` renders a `600x220` SVG bell curve with Gaussian gradient fill, 50% chance line, 52.8% human median, 75.0% Frontier AI pin, and user pin.
  - `CredentialCardModal.tsx` generates a standalone `960x620` XML-escaped SVG certificate (`generateCredentialSvg`) with 3 metric cards, status ribbon, and the 64-char SHA-256 audit hash.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Codebase Scale & Dataset Composition
Measured directly from the repository working tree (excluding `.git`, `node_modules`, `__pycache__`, `.pytest_cache`):
- **Total Tracked Non-SVG Files**: `97` files (`18,866` total lines across code, config, data, and docs).
- **Python Source & Tests**: `8,531` lines across `backend/` and `tests/`.
- **TypeScript / TSX Frontend**: `5,454` lines across `frontend/src/`.
- **Static Thumbnail Assets**: `72` SVG files (`challenge_01_a.svg` through `challenge_36_b.svg`) in `backend/app/static/thumbnails/`.
- **Curated Seed Dataset**: `36` challenges in `backend/data/seed_challenges.json`, stratified to an exact 50/50 ground-truth split (`18` Variant A winners, `18` Variant B winners) across 4 visual motifs, each passing $N \ge 20,000$ and $p < 0.05$.

### 5.2 Automated Test Suite Execution (`pytest -q`)
Executed `pytest -q` directly against the repository (`tests/` with `pythonpath = backend`, `asyncio_mode = auto`):
- **Result**: **`95 passed in 13.91s`** (0 failures, 0 skipped).
- **Test Breakdown by Suite**:
  - `tests/test_health.py` (`2` tests): `/health` status and CORS middleware headers.
  - `tests/integration/test_e2e_gameplay.py` (`1` test): Full 3-round, 30-attempt gameplay lifecycle, `VerificationAuditLog` generation, tamper-evident hash check, and session reset.
  - `tests/integration/test_live_eval_integration.py` (`7` tests): OpenRouter live runner persistence, `--limit` smoke execution, idempotency, dynamic scorecard comparator inclusion, CLI argument resolution, `--dry-run`, and CLI smoke execution (HTTP calls mocked via `unittest.mock.patch` on `httpx.Client.post` with monkeypatched `OPENROUTER_API_KEY`).
  - `tests/spec/test_significance_gate.py` (`17` tests): Two-proportion z-test edge cases, $N \ge 20,000$ / $p < 0.05$ gate rejections, and Wilson score interval boundary/warning checks.
  - `tests/spec/test_eval_runner.py` (`15` tests): Pinned `v1.0.0` prompt integrity, SHA-256 determinism, token/latency/cost ranges across all 3 mock models, accuracy distributions, reasoning diversity, DB idempotency, and OpenRouter adapter error/response handling.
  - `tests/spec/test_game_engine.py` (`11` tests): Session creation, unseen SQL exclusion, 10-item round cap, 409 duplicate rejection, ground-truth concealment in `ChallengePublic`, and `POST /api/sessions/reset`.
  - `tests/spec/test_scorecard.py` (`11` tests): Empty/Round 1/Round 3 verified/unverified scorecards, 401/404 handling, header vs. cookie resolution, and public `/{session_id}` parity.
  - `tests/spec/test_ingestion.py` (`10` tests): Significance gate rejections, provenance validation, batch summary, `/api/admin/ingest`, `seed_challenges.json` integrity, and `/static` SVG serving.
  - `tests/spec/test_verification.py` (`10` tests): Round advancement guards, `>= 22/30` pass/fail boundary, SHA-256 tamper detection, and API progression endpoints.
  - `tests/spec/test_motif_analysis.py` (`5` tests): Empty/partial motif breakdowns, frontier delta math, $\pm 0.05$ verdict thresholds, and scorecard integration.
  - `tests/spec/test_percentile.py` (`6` tests): WONO constants, median/frontier/top-2% thresholds, `[0.1, 99.9]` clamping, 25-point curve geometry, and scorecard integration.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Key Architectural Trade-offs
1. **Pre-Computed Model Predictions vs. Real-Time Inference**:
   - *Trade-off*: Running live VLMs during gameplay adds 1–5s latency and API outage risk. Humark pre-computes predictions into `model_predictions` via `app.eval.runner` (`mock-*` or OpenRouter CLI). This guarantees sub-10ms `AttemptReceipt` responses at the cost of requiring an offline runner pass whenever new challenges or live models are added.
2. **Deterministic Challenge Ordering (`Challenge.id.asc()`) vs. Randomized Sampling**:
   - *Trade-off*: `get_next_unseen_challenge()` orders unseen challenges deterministically by `Challenge.id.asc()` rather than `ORDER BY RANDOM()`. This ensures reproducible round sequences across participants and tests, though it relies on the seed dataset (`seed_challenges.json`) being balanced across motifs and A/B winners.
3. **Sync SQLAlchemy Engine (`psycopg2`) alongside `asyncpg` Dependencies**:
   - *Trade-off*: Although `requirements.txt` and `docker-compose.yml` declare `postgresql+asyncpg://`, `backend/app/db/session.py` normalizes `postgresql+asyncpg://` to `postgresql+psycopg2://` and uses synchronous `Session` dependencies. This simplifies transaction management and SQLite `StaticPool` test parity, while sacrificing async DB connection pooling under high concurrency.
4. **Client-Side Guest Cookies vs. Authenticated Accounts**:
   - *Trade-off*: Zero-signup guest sessions (`X-Session-ID` + `humark_session_id` cookie) maximize funnel completion, while `UniqueConstraint(session_id, challenge_id)` and server-side SHA-256 `VerificationAuditLog` hashing prevent in-session tampering. However, a user can still start fresh sessions via `/api/sessions/reset` to retry.

### 6.2 Confirmed Failure Modes & Implemented Countermeasures
Documented in `docs/BUGLOG.md` and git history (`7791e15`, `7ae8c97`, `fbd5c75`, `3f31be5`, `2ceba8c`):
1. **Hybrid Cookie/LocalStorage Reset Desynchronization (`B-002`)**:
   - *Failure*: Clearing `localStorage` alone allowed the browser to re-send `humark_session_id` cookies to idempotent `POST /api/sessions`, returning a completed session and leaving `GamePage.tsx` blank.
   - *Countermeasure*: Added `POST /api/sessions/reset` (`create_new_session`), explicit cookie expiration (`max-age=0`) in `client.ts`, and fallback UI in `GamePage.tsx`.
2. **Double-Scaled Verification Percentages (`B-004`)**:
   - *Failure*: `evaluate_verification()` previously stored `cumulative_accuracy` as `0–100` while `VerificationBadge.tsx` multiplied by `100`, rendering `8333.0%`.
   - *Countermeasure*: Standardized backend `cumulative_accuracy` to unit proportions `[0.0, 1.0]` and added defensive bounds checking (`rawAccuracy > 1.0 ? rawAccuracy : rawAccuracy * 100`) in `VerificationBadge.tsx`.
3. **Unescaped SVG Entities, Wilson `NaN%`, & Dataset Position Bias (`B-003`)**:
   - *Failure*: Unescaped `&` broke SVG XML parsing; `WilsonInterval` property mismatches (`lower`/`upper` vs `ci_lower`/`ci_upper`) produced `NaN%`; `seed_challenges.json` had a 29A/7B winner skew.
   - *Countermeasure*: Escaped XML entities across all 72 SVGs and `CredentialCardModal.tsx`, added dual-property fallbacks in `Scorecard.tsx`, and rebalanced `seed_challenges.json` to 18A/18B.
4. **Keyboard Layout & Modal Shortcut Collisions (`B-001`, `2ceba8c`)**:
   - *Failure*: Binding only `e.key` missed physical keycodes on non-US layouts, and `ReceiptModal` `Enter`/`Space` listeners intercepted keystrokes while `PromptInspectorModal` was open.
   - *Countermeasure*: Standardized `ChallengeCard.tsx` on spatial `ArrowLeft`/`A`/`KeyA` and `ArrowRight`/`B`/`KeyB`, and guarded `ReceiptModal.tsx` against active `[aria-labelledby="prompt-inspector-title"]` overlays.
