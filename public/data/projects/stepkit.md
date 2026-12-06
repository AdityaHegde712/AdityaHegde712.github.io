# StepKit: Transactional PostgreSQL Pipeline, Content-Addressed Ingestion Engine, and Mobile QR Guide Player

## 1. Executive Summary & Problem Framing

### 1.1 The Operational Hazard of Flat-Pack Assembly Manuals
Consumer flat-pack furniture assembly manuals are predominantly distributed as static, multi-page PDF documents composed of wordless line drawings, exploded-view diagrams, and dense hardware tables. While commercial interactive assembly platforms (e.g., Assemblio, Cadasio, Canvas GFX Envision, Cortona3D RapidManual) exist, they require clean upstream CAD assemblies rather than the legacy PDF manuals manufacturers already ship. Translating a raw PDF into a mobile-first, step-by-step experience introduces several hard engineering and security problems:

1. **Untrusted PDF Parsing & Resource Exhaustion**: A user-uploaded PDF is an executable-adjacent program parsed by native C libraries (MuPDF via `pymupdf`). Without strict pre-allocation and wall-clock bounds, a 520-byte PDF with an inflated `/MediaBox [0 0 6000 6000]` can expand to 833 MB of raster samples, and a 208 KB PDF with 2,000 pages can exhaust worker memory or stall the event loop indefinitely.
2. **Distributed State Drift & Lost Wakeups**: Multi-stage document pipelines (ingest, layout, segmentation, enrichment, draft assembly) frequently suffer from split-brain failures when job queues (e.g., Redis/Celery) commit independently of domain state, or when workers crash mid-stage and leave orphaned claims or partial rows.
3. **Immutable Printed QR Targets vs. Iterative Re-processing**: Physical QR codes printed on furniture packaging cannot be recalled. If a pipeline stage re-runs to improve segmentation or enrichment, live-assembled views would silently mutate the content behind an already-printed QR code unless published snapshots are structurally frozen.
4. **Unauthenticated Public Surface & Oracle Leaks**: StepKit intentionally ships without user accounts, billing, or multi-tenancy in v1. Consequently, public endpoints (`/g/{slug}`, `/player/{slug}`, `/blobs/{key}`, `/guides/{id}/qr.png`) rely entirely on high-entropy bearer identifiers (82.7-bit public slugs, 122-bit UUIDv4 guide IDs, 256-bit SHA-256 blob digests, and 256-bit URL-safe authoring capabilities). Distinct error responses, access-log leakage, or unscoped blob endpoints immediately become enumeration or confirmation oracles.
5. **Dual-Origin Container Networking**: In containerized deployments, a Next.js server-side renderer fetches guide JSON over the internal Docker network (`http://api:8000`), whereas a mobile phone scanning a QR code on the LAN cannot resolve `localhost` or Docker service names and must load `<img src>` assets from the host's LAN API origin (`API_PUBLIC_BASE_URL`).

### 1.2 Core System Hypothesis & Technical Objective
`StepKit` addresses these hazards through a **Phase 0 walking-skeleton architecture** that executes the full end-to-end PDF-to-mobile-player pipeline deterministically without fabricating prose or relying on unverified external model calls:

- **PostgreSQL-Native Transactional Job Queue**: Jobs reside in the `jobs` table alongside domain tables (`guides`, `guide_versions`, `pages`, `regions`, `steps`, `parts`) and are claimed atomically via `SELECT ... FOR UPDATE SKIP LOCKED`. Stage outputs, status transitions, and next-stage enqueues commit in a single `AsyncSession.begin()` transaction, eliminating lost wakeups and removing Redis/Celery from the stack.
- **Idempotent Stage Semantics Keyed on `(guide_id, stage)`**: Every pipeline stage is a pure async function returning a `StageOutput(rows=..., patches=...)`. `StageRunner` owns the transaction, deletes and replaces stage-owned rows wholesale (or resets/applies patched fields), and transitions `GuideStatus` via an immutable transition table (`LEGAL_TRANSITIONS`) that permits self-loops for safe visibility-timeout reclaim.
- **Structural Ports & Phase 0 Honest Stand-Ins**: `stepkit_core.ports` defines `typing.Protocol` interfaces (`Ingestor`, `LayoutAnalyzer`, `StepSegmenter`, `PartExtractor`, `StepEnricher`, `VlmClient`, `BlobStore`, `JobQueue`) with zero executable logic. Phase 0 wires `PdfIngestor` (200 DPI PyMuPDF rasterizer), `PassthroughLayoutAnalyzer` (full-page `diagram` region), `OnePageOneStepSegmenter` (1:1 page-to-step with `instruction_text=None`), and `no_enrichment_stage`, rendering a client-side placeholder (`"No instruction text yet."`) rather than storing synthetic prose.
- **Fail-Closed Upload & Public Read Bounds**: The FastAPI edge enforces streaming size caps (`MAX_UPLOAD_BYTES=26,214,400`), minimum upload goodput (`128 KiB/s` after a `2.0s` grace), idle timeouts (`10.0s`), PDF magic-byte verification (`%PDF-`), bounded upload concurrency (`MAX_CONCURRENT_UPLOADS=4`), and bounded public read concurrency (`MAX_CONCURRENT_PUBLIC_READS=15`) with an isolated health-check engine pool.
- **Dual Player Delivery & Capability-Protected Authoring**: Guides are rendered via a Next.js 15 App Router SSR player (`apps/web/app/g/[slug]/page.tsx`) with custom pinch/double-tap zoom and `history.pushState` navigation, alongside a self-contained server-rendered HTML fallback in FastAPI (`apps/api/stepkit_api/player_html.py`). Private authoring review and page-selection state use SHA-256-hashed bearer capabilities (`authoring_token_hash`) with optimistic concurrency (`selection_revision`).

### 1.3 Runtime Topology & Current Implementation Scope
- **Current Phase Status**: Phase 0 (Walking Skeleton) is complete and operational, augmented by an in-progress authoring capability surface (`authoring.py`, migration `0004_authoring_columns.py`, and Next.js `/api/author/[...path]` proxy). Real layout analysis (Docling / DocLayout-YOLO) and VLM enrichment (`HostedVlmClient` / `LocalVlmClient`) are deferred to Phases 1 and 2; `tests/test_no_hosted_model_calls.py` statically forbids hosted-inference SDK imports in shipped packages.
- **Workspace Members**: `packages/core` (`stepkit-core`), `apps/api` (`stepkit-api`), `worker` (`stepkit-worker`), plus the standalone Node 22 / Next.js 15 frontend (`apps/web`) and `infra/` Docker Compose stack.

---

## 2. Architecture & Technical Stack

### 2.1 System Architecture Diagram

```text
+-----------------------------------------------------------------------------------+
|                                External Clients                                   |
|  [Desktop Author / CLI]                     [Mobile Phone via Printed QR Code]    |
|   POST /guides, PUT selection                GET /g/{slug}?step=N, GET /blobs/... |
+------------+-----------------------------------------------+----------------------+
             |                                               |
             v                                               v
+-----------------------------------+       +---------------------------------------+
|  Next.js 15 Web App (:3000)       |       |  FastAPI HTTP Service (:8000)         |
|  - middleware.ts (CSP + nonce)    |       |  - SecurityHeadersMiddleware          |
|  - app/g/[slug]/page.tsx (SSR)    |       |  - SlugRedactingFilter (uvicorn)      |
|  - components/Player.tsx (zoom)   |       |  - /healthz (isolated health_engine)  |
|  - app/api/guides & author proxy  +------>+  - routers: guides, authoring, qr,    |
|    (streams via API_BASE_URL)     | HTTP  |    player, page, blobs                |
+-----------------------------------+       +----+----------------------+-----------+
                                                 |                      |
                                    asyncpg/SQL  |                      | Local I/O
                                                 v                      v
+-----------------------------------+       +--------------+    +-------------------+
|  Background Worker (stepkit_worker)|       | PostgreSQL   |    | LocalBlobStore    |
|  - Worker.run() 1s poll loop      |<----->| 16.4-alpine  |    | /app/data/blobs   |
|  - SELECT ... FOR UPDATE SKIP LOCKED      | - guides     |    | (0o700 / 0o600,   |
|  - StageRunner (single Tx/stage)  |       | - guide_ver. |    |  SHA-256 atomic   |
|  - RASTERIZED -> LAID_OUT ->      |       | - pages      |    |  staging replace) |
|    SEGMENTED -> ENRICHED ->DRAFTED|<------+ - regions    |<-->+-------------------+
|  - SIGTERM graceful drain (180s)  |       | - steps/parts|    (shared named volume)
+-----------------------------------+       | - jobs       |
                                            +--------------+
```

### 2.2 Workspace Directory Layout
Tracked and active workspace files (151 non-lockfile files, 22,333 lines total; 144 tracked files including lockfiles at 24,546 lines):

```text
StepKit/
├── pyproject.toml                   # uv virtual workspace root, mypy strict config, poe tasks
├── ruff.toml                        # Ruff lint/format rules (py312, ASYNC, DTZ, PTH, T20)
├── alembic.ini                      # Alembic migration entrypoint (script_location)
├── conftest.py                      # Root pytest fixtures (testcontainers postgres:16.4-alpine)
├── .env.example                     # Committed env template (never .env)
├── .github/workflows/ci.yml         # GitHub Actions CI: static (ruff+mypy) & test (pytest+cov)
├── packages/core/
│   ├── pyproject.toml               # stepkit-core: pydantic, sqlalchemy, alembic, asyncpg, pymupdf, pillow
│   ├── migrations/versions/         # 0001_initial .. 0004_authoring_columns
│   └── stepkit_core/
│       ├── settings.py              # Workspace-root anchoring & Decimal spend cap ($20.00 max)
│       ├── errors.py                # UserFacing structural Protocol
│       ├── clock.py                 # UTC clock helper
│       ├── domain/                  # Pure Pydantic models (Guide, GuideDocument, Page, Region, Step, Part, BBox, AuthoringState)
│       ├── ports/                   # Zero-logic typing.Protocol seams & frozen BlobRef / JobRecord
│       ├── adapters/                # PdfIngestor, PassthroughLayoutAnalyzer, OnePageOneStepSegmenter, LocalBlobStore
│       ├── pipeline/                # stages.py, transitions.py, runner.py, draft.py
│       └── store/                   # models.py (SQLAlchemy), repositories.py, queue.py, session.py
├── apps/api/
│   ├── pyproject.toml               # stepkit-api: fastapi, uvicorn, pydantic-settings, python-multipart, qrcode
│   └── stepkit_api/
│       ├── main.py                  # App factory create_app(), lifespan, /healthz, SecurityHeadersMiddleware
│       ├── settings.py              # ApiSettings, QR geometry bounds, player_url()
│       ├── deps.py                  # AppResources, session scope, MAX_CONCURRENT_PUBLIC_READS=15 semaphore
│       ├── access_log.py            # SlugRedactingFilter for uvicorn.access
│       ├── refusals.py              # Standardized JSON error refusal + fixed-token warning log
│       ├── player_html.py           # Self-contained HTML/CSS/JS fallback player with SHA-256 CSP hashes
│       └── routers/                 # guides.py, authoring.py, player.py, page.py, blobs.py, qr.py
├── worker/
│   ├── pyproject.toml               # stepkit-worker: stepkit-core, pydantic-settings
│   └── stepkit_worker/
│       ├── __main__.py              # CLI entrypoint, SIGINT/SIGTERM handlers
│       ├── loop.py                  # Worker poll loop, drain-before-exit, exception isolation
│       ├── stages.py                # Composition root: build_stages() & no_enrichment_stage()
│       ├── settings.py              # WorkerSettings (poll interval, worker_id = <host>-<pid>)
│       └── logs.py                  # Structured JSON formatter with correlation keys
├── apps/web/                        # Next.js 15.5 + React 19 + Tailwind CSS v4 + TypeScript 5.6
│   ├── middleware.ts                # Per-request nonce CSP & baseline security headers
│   ├── next.config.ts               # output: "standalone"
│   ├── lib/guide.ts                 # Dual-origin fetchGuide(), absoluteImageUrl(), parseStep(), clampStep()
│   ├── components/Player.tsx        # Client player: pinch/double-tap zoom, swipe, keyboard, pushState
│   ├── app/g/[slug]/page.tsx        # SSR mobile player route (force-dynamic)
│   ├── app/api/_internal/proxy.ts   # Streaming reverse proxy rewriting /author/ Location headers
│   ├── app/api/guides/route.ts      # Same-origin POST /api/guides proxy
│   ├── app/api/author/[...path]/    # Same-origin GET/PUT/POST authoring proxy
│   └── tests/player.spec.ts         # Playwright iPhone 14 (390x844) E2E suite
├── infra/
│   ├── docker-compose.yml           # postgres, migrate (one-shot), api, worker, web (profiled)
│   ├── api.Dockerfile               # Multi-stage python:3.12.13-slim-bookworm + uv 0.11.32
│   ├── worker.Dockerfile            # Byte-identical base layer for cache sharing
│   ├── web.Dockerfile               # Multi-stage node:22.23.4-bookworm-slim standalone build
│   └── worker_healthcheck.py        # Direct asyncpg SELECT 1 probe
├── tools/seed_demo.py               # Generates 8-page PDF in-memory, uploads, polls to DRAFTED, saves demo-qr.png
└── tests/                           # Root integration & static-guard suites
```

### 2.3 Complete Technology Breakdown
- **Python Runtime & Tooling**: Python `3.12` (`.python-version`), `uv` workspace with `uv.lock`, `poethepoet` (`uv run poe <task>`) replacing `make` for cross-platform Windows/Linux parity, `ruff` (line length 100, strict `ASYNC`, `DTZ`, `PTH`, `T20`), and `mypy --strict` across all source trees and test suites.
- **Backend & Persistence**: `FastAPI >=0.115`, `Uvicorn[standard] >=0.34`, `Pydantic >=2.10`, `pydantic-settings >=2.7`, `SQLAlchemy[asyncio] >=2.0.36`, `Alembic >=1.14`, `asyncpg >=0.30`, `PostgreSQL 16.4-alpine`.
- **PDF & Imaging**: `pymupdf >=2.0,<3`, `Pillow >=11.0`, `qrcode[pil] >=8.0`.
- **Frontend**: `next ^15.5.0`, `react ^19.1.0`, `react-dom ^19.1.0`, `tailwindcss ^4.1.0`, `typescript ^5.6.0`, `@playwright/test ^1.50.0`.
- **Containerization**: Docker multi-stage builds (`python:3.12.13-slim-bookworm`, `node:22.23.4-bookworm-slim`, `uv:0.11.32`), non-root `stepkit` (UID 1000) and `node` (UID 1000) users, `cap_drop: ["ALL"]`, `no-new-privileges:true`, `read_only: true` root filesystems with `tmpfs: ["/tmp"]`.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Ingestion & Upload Flow (`POST /guides`)
1. **Header Pre-Screen**: `upload_guide` checks `Content-Length` against `max_upload_bytes + MULTIPART_ENVELOPE_ALLOWANCE` (25 MiB + 8 KiB) before acquiring any concurrency slot, immediately returning `413` for oversized declarations.
2. **Slot Acquisition & Bounded Streaming**: Acquires one of `MAX_CONCURRENT_UPLOADS = 4` semaphore slots (`2.0s` wait -> `503 Retry-After: 5`). Inside `asyncio.timeout(upload_read_timeout_seconds(limit))`, `_bounded_stream` reads request chunks, enforcing:
   - Exact byte limit (`25 MiB + 8 KiB` on the raw multipart stream, `25 MiB` on the extracted file part).
   - `UPLOAD_IDLE_SECONDS = 10.0` per-chunk idle timeout.
   - `MIN_UPLOAD_BYTES_PER_SECOND = 128 * 1024` (128 KiB/s) sustained goodput after a `2.0s` grace period (`UPLOAD_READ_GRACE_SECONDS`), returning `408` on slowloris/drip uploads.
3. **Media & Magic Validation**: Verifies the `file` multipart field's declared `Content-Type` is `application/pdf` (`415` otherwise) and that the payload begins with `b"%PDF-"` (`422` otherwise).
4. **Content-Addressed Write & Transactional Enqueue**: Writes the PDF bytes to `LocalBlobStore.put(data, "application/pdf")` -> `sha256(data).hexdigest()`, drops `data` from memory, and releases `upload_slots` *before* opening the DB transaction. Within a single `async with db.begin()` block, mints a 16-char `public_slug` (`secrets.choice`, 82.7 bits), creates a 32-byte URL-safe `authoring_capability` (storing only its SHA-256 digest in `guides.authoring_token_hash`), inserts the `Guide` row (`status=RECEIVED`), and calls `enqueue_stage(db, guide.id, GuideStatus.RASTERIZED)`. Returns `202 Accepted` with `Location: /author/guides/{capability}`.

### 3.2 Worker Polling & Stage Execution Pipeline
The worker (`Worker.run()`) polls `PostgresJobQueue.claim(worker_id)` every `1.0s` (`POLL_INTERVAL_SECONDS`):

```text
RECEIVED ──(PdfIngestor: 200 DPI PNGs)──> RASTERIZED
                                              │
         (PassthroughLayoutAnalyzer: full-page BBox)
                                              v
                                          LAID_OUT
                                              │
         (OnePageOneStepSegmenter: 1 page = 1 Step)
                                              v
                                          SEGMENTED
                                              │
         (no_enrichment_stage: empty StageOutput)
                                              v
                                          ENRICHED
                                              │
         (assemble_document: validate & check pages)
                                              v
                                           DRAFTED ──(Human publish_guide)──> GuideVersion (JSONB)
```

- **Atomic Claim**: `PostgresJobQueue.claim` executes a single `UPDATE jobs ... WHERE id IN (SELECT id FROM jobs WHERE ... ORDER BY next_attempt_at, id LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING *` statement, matching `PENDING`/`FAILED` jobs whose `next_attempt_at <= now` or `CLAIMED` jobs whose `claimed_at <= now - VISIBILITY_TIMEOUT` (5 minutes).
- **Single-Transaction Stage Execution**: `StageRunner.run(guide_id, stage, job=job)` opens `async with self._session.begin()` (with `autobegin=False`), validates `check_job_target(guide.status, stage)`, executes `stage_fn(guide, outputs)`, calls `StageOutputRepository.replace(guide_id, stage, output)` to atomically replace stage-owned rows or apply field patches, advances `guide.status` (clearing `last_error`), marks the job `DONE` (fenced on `(claimed_by, claimed_at)`), and enqueues `STAGE_SUCCESSOR[stage]` if non-`None`.
- **Failure Isolation & Rollback**: If `stage_fn` raises an `Exception`, the stage transaction rolls back completely. `StageRunner` opens a second transaction to set `guide.status = FAILED` and `guide.last_error = summarise_failure(exc)` (capped at 2,000 chars with redacted DSNs/paths) and marks the job `FAILED` (exponential backoff `5s * 2^(attempts-1)`) or `DEAD` after `MAX_ATTEMPTS = 3`.

### 3.3 Authoring Selection, Publishing & Mobile Playback
1. **Authoring Review**: Holders of the capability token can fetch `GET /author/guides/{capability}` (`AuthoringSnapshot` with page previews and selection state) and submit `PUT /author/guides/{capability}/selection` with `expected_revision` (optimistic locking via `409 Conflict` on stale revisions).
2. **Publishing**: `publish_guide(session, guide_id, blobs)` verifies `check_transition(guide.status, GuideStatus.PUBLISHED)` (only `DRAFTED` guides may be published), calls `assemble_document` to build a deeply frozen `GuideDocument`, and persists it as JSONB in `guide_versions` (`GuideVersionRepository.publish`) with an incrementing `version_number`. The `Guide.status` remains `DRAFTED` so subsequent stage re-runs and re-publishes remain legal without mutating prior `GuideVersion` snapshots.
3. **QR Resolution & Playback**: `GET /guides/{guide_id}/qr.png` renders a level-M QR PNG encoding `{PLAYER_BASE_URL}/g/{slug}` with 4-module quiet zones. When a phone scans the QR code:
   - **Next.js Player (`apps/web/app/g/[slug]/page.tsx`)**: Server-side fetches `GET {API_BASE_URL}/player/{slug}` (`cache: "no-store"`), rewrites relative `/blobs/{key}` URLs to `{API_PUBLIC_BASE_URL}/blobs/{key}`, clamps `?step=N` server-side, and renders `Player.tsx` in the initial HTML payload.
   - **FastAPI HTML Fallback (`apps/api/stepkit_api/routers/page.py`)**: Serves the same `GuideDocument` directly at `:8000/g/{slug}` using `player_html.py` with inline CSS/JS SHA-256 CSP hashes.
   - **Blob Delivery (`GET /blobs/{key}`)**: Checks `StageOutputRepository.page_image_is_referenced(key)` against `pages.image_blob_key` (blocking access to raw uploaded PDFs in `guides.source_blob_key`), sniffs the first 16 bytes against PNG/JPEG/WebP magic numbers, and streams the file via `_BlobFileResponse` (`FileResponse`) with `Cache-Control: public, max-age=31536000, immutable`.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Core Domain Models & Immutability (`packages/core/stepkit_core/domain/`)
All domain entities inherit from `DomainModel` (`extra="forbid"`, strict Pydantic v2 models):
- **`Guide` & `GuideVersion` (`guide.py`)**: `Guide` uses client-generated `uuid.uuid4()` primary keys and client-generated UTC `AwareDatetime` timestamps (`created_at`, `updated_at`) so retried inserts never diverge from domain state. `source_filename` is validated by `_filename_must_be_a_plain_label` to reject `/`, `\`, whitespace-only names, and C0 control characters (`< 0x20`). `GuideVersion` is `frozen=True` and embeds the entire `GuideDocument`.
- **`GuideDocument`, `DocumentStep`, `DocumentPart` (`document.py`)**: Deeply frozen (`frozen=True` with `tuple` collections). `GuideDocument` normalizes `created_at` to canonical UTC (`astimezone(UTC)`) for byte-identical re-publish comparisons and enforces contiguous `1..n` step ordinals via a model validator (reporting duplicates before gaps). `DocumentStep.instruction` preserves `None` verbatim rather than storing a placeholder string.
- **`BBox` (`bbox.py`)**: Frozen normalized `[0.0, 1.0]` rectangle (`x0, y0, x1, y1`) with `x1 > x0` and `y1 > y0` validation so regions remain DPI-independent and hashable for crop caching.
- **`PublicSlug` (`slug.py`)**: `PUBLIC_SLUG_PATTERN = r"^[a-z0-9]{8,32}$"`. `generate_public_slug()` draws 16 characters from a 36-symbol alphabet via `secrets.choice` ($\log_2(36) \times 16 \approx 82.7$ bits).
- **`AuthoringState` (`authoring.py`)**: Frozen model holding `guide_id`, `selection_revision >= 0`, and unique positive `selected_page_ordinals`; excludes `authoring_token_hash` so capability digests never leave the persistence boundary.

### 4.2 Settings, Workspace Anchoring & Spend Ceiling (`packages/core/stepkit_core/settings.py`)
- **Workspace-Root Anchoring**: Because the API, worker, Alembic, and pytest execute from different working directories, relative paths (`BLOB_STORE_PATH=./data/blobs`, `VLM_FIXTURE_PATH=./tests/fixtures/vlm`) are resolved against `repository_root()`, which walks `_MODULE_PATH.parents` until `is_repository_root(path)` confirms: (1) `pyproject.toml` declares `[tool.uv.workspace]`, (2) `uv.lock` exists beside it, and (3) `_MODULE_PATH.is_relative_to(path)`. NUL bytes and empty strings raise `SettingsError` (naming only the variable, never the value).
- **Non-Raisable Spend Cap**: `MAX_HOSTED_SPEND_USD = Decimal("20.00")`. `HOSTED_VLM_SPEND_CAP_USD` is parsed strictly via `Decimal(str)` (no `float`), rejecting non-finite (`NaN`, `Infinity`), negative, or `> 20.00` values.

### 4.3 Persistence, Migrations & Queue Concurrency (`packages/core/stepkit_core/store/`)
- **Schema & Constraints (`models.py`)**: Four Alembic migrations (`0001_initial.py` through `0004_authoring_columns.py`) define `guides`, `guide_versions`, `pages`, `regions`, `steps`, `parts`, and `jobs`. PostgreSQL-native `CHECK` constraints (`~ '^[0-9a-f]{64}$'`, `~ '^[a-z0-9]{8,32}$'`, `jsonb_typeof(document) = 'object'`, `selection_revision >= 0`) duplicate domain invariants at the storage layer. Enums use `native_enum=False` (`VARCHAR(32)` + `CHECK`) with `values_callable` to persist lowercase/exact wire values without `ALTER TYPE` migration locks.
- **Session Discipline (`session.py`)**: `create_session_factory` sets `autobegin=False` and `expire_on_commit=False`. Any repository or queue method called outside an explicit `async with session.begin()` raises immediately.
- **Repository Boundary (`repositories.py`)**: `test_store_boundary.py` enforces that ORM `*Row` classes never leak into repository return types or public signatures. `StageOutputRepository.replace(guide_id, stage, output)` maps `STAGE_OUTPUT_ROWS` (`RASTERIZED -> PageRow`, `LAID_OUT -> RegionRow`, `SEGMENTED -> (StepRow, StepRegionRow)`, `ENRICHED -> PartRow`) to delete prior stage rows and insert replacements, while `_reset_patched_fields` / `_apply_patch` handles `ENRICHED` patches on `StepRow.instruction_text`.
- **Job Queue Mechanics (`queue.py`)**:
  - `enqueue` uses `INSERT ... ON CONFLICT (guide_id, stage) WHERE state = 'pending' DO UPDATE SET id = jobs.id RETURNING *` so duplicate pending enqueues are idempotent no-ops returning the existing `JobRecord`.
  - `complete` and `fail` fence updates on `_owned_by(job)` (`id`, `state == CLAIMED`, `claimed_by`, `claimed_at`), preventing an overrunning worker from mutating a job reclaimed by another worker after `VISIBILITY_TIMEOUT = timedelta(minutes=5)`.
  - Retry backoff is `BACKOFF_BASE * (1 << (attempts - 1))` (`5s`, `10s`) up to `MAX_ATTEMPTS = 3`, after which `fail` transitions the job to `JobState.DEAD`.

### 4.4 Pipeline State Machine, Failure Redaction & Draft Validation (`packages/core/stepkit_core/pipeline/`)
- **State Machine (`stages.py`, `transitions.py`)**: `STAGE_SUCCESSOR` and `LEGAL_TRANSITIONS` are wrapped in `MappingProxyType`. Every active stage (`RASTERIZED`, `LAID_OUT`, `SEGMENTED`, `ENRICHED`, `DRAFTED`) allows a self-transition (`S -> S`) for visibility-timeout idempotency and a failure transition (`S -> FAILED`). `FAILED` can retry any of the five stage targets, while `PUBLISHED` is terminal in the status enum (`GuideStatus`).
- **Failure Summarization (`runner.py`)**: `summarise_failure(exc)` produces a 2,000-char-bounded string whose **first line** is the only text `publishable_summary()` exposes on unauthenticated API responses:
  - If `is_user_facing(exc)` (`stepkit_core.errors.UserFacing` structural protocol), line 1 is the sanitized `str(exc)` (URLs and Windows/POSIX paths replaced with `[redacted]`, newlines collapsed) and the `__cause__` chain walk stops immediately to avoid leaking PDF engine internals.
  - For all other exceptions, line 1 is `"{TypeName} [error_id={12-hex-chars}]"`, while subsequent lines record up to `MAX_CHAIN = 3` chained exceptions and `MAX_FRAMES = 8` deepest stack frames (basenames only).
- **Draft Validation (`draft.py`)**: `assemble_document` enforces `MAX_DOCUMENT_STEPS = 2000`, non-empty steps, non-orphaned `region_ids`, at least one image URL per step (deduplicated across regions on the same page), and full coverage of `list_selected_pages(guide.id)`.

### 4.5 Adapters & Resource Bounds (`packages/core/stepkit_core/adapters/`)
- **`PdfIngestor` (`ingest/pdf.py`)**: Renders PDFs at `RASTER_DPI = 200` via `pymupdf` inside `asyncio.to_thread`. Enforces four upload-bomb bounds raising `UnprocessablePdf` (`user_facing = True`):
  1. `MAX_PDF_BYTES = 64 MiB` (resident source ceiling)
  2. `MAX_PAGES = 500`
  3. `MAX_PIXELS = 40,000,000` (checked from `page.rect` *before* `get_pixmap` allocates)
  4. `INGEST_TIMEOUT_SECONDS = 120.0` (wall-clock timeout)
  Rasters are streamed one page at a time with explicit `del` between iterations so peak raster memory stays bounded to a single page.
- **`LocalBlobStore` (`blob/local.py`)**: Content-addresses bytes via `sha256(data).hexdigest()`. `_path(key)` re-validates `BLOB_KEY_PATTERN` before every `Path` join. Writes use a temporary staging file (`0o600` inside a `0o700` root) followed by `Path.replace` and skip existing regular non-symlink files (`is_file() and not is_symlink()`). `url(ref)` returns `/blobs/{key}` rather than `file://` URIs.
- **`PassthroughLayoutAnalyzer` & `OnePageOneStepSegmenter`**: `layout_stage` gathers page blobs concurrently (`asyncio.gather`) and emits one `RegionKind.DIAGRAM` with `BBox(0.0, 0.0, 1.0, 1.0)` per page. `OnePageOneStepSegmenter` sorts selected pages by `ordinal` and emits one `Step` per page with `instruction_text=None`.

### 4.6 FastAPI Edge, Security Controls & Endpoints (`apps/api/stepkit_api/`)
| Method & Path | Router | Purpose & Key Guards |
| :--- | :--- | :--- |
| `GET /healthz` | `main.py` | Runs `SELECT 1` on dedicated `health_engine` pool; returns `200` or `503` without leaking DSN. |
| `POST /guides` | `routers/guides.py` | Bounded streaming PDF upload (`4` slots, `25 MiB`, `128 KiB/s` floor, `%PDF-` magic); returns `202` + `Location` capability. |
| `GET /guides/{guide_id}` | `routers/guides.py` | Returns `GuideStatusResponse` (`status`, `stage`, `publishable_summary(last_error)`). |
| `GET /author/guides/{capability}` | `routers/authoring.py` | Capability-authenticated snapshot of guide status, `selection_revision`, and page previews. |
| `PUT /author/guides/{capability}/selection` | `routers/authoring.py` | Optimistic-locked (`expected_revision`, `409`) page selection update; enqueues `LAID_OUT` if `RASTERIZED`. |
| `GET /player/{slug}` | `routers/player.py` | Behind `public_read_slot` (`15` slots); prefers `GuideVersionRepository.latest`, falls back to live `assemble_document` if `DRAFTED`; conditional `ETag`/`If-None-Match` (`304`); uniform `404` body/headers. |
| `GET /g/{slug}` | `routers/page.py` | Behind `public_read_slot`; server-rendered HTML fallback player (`player_html.py`) with SHA-256 CSP hashes and `?step=N` clamping. |
| `GET /blobs/{key}` | `routers/blobs.py` | Behind `public_read_slot`; DB-scoped to `pages.image_blob_key`, 16-byte magic-number sniffing (`png`/`jpeg`/`webp` or `application/octet-stream` attachment), `FileResponse` streaming, `immutable` cache. |
| `GET /guides/{guide_id}/qr.png` | `routers/qr.py` | Behind `public_read_slot`; renders level-M QR PNG (`box_size=8`, `border=4`) for `player_url(player_base_url, slug)`; `ApiSettings` validates origin fits `MAX_QR_VERSION` at `30 mm` / `0.5 mm` pitch. |

- **Middleware & Log Hardening**: `SecurityHeadersMiddleware` sets `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `X-Frame-Options: DENY` on every response. `SlugRedactingFilter` (`access_log.py`) rewrites slug-shaped path segments in `uvicorn.access` logs to `#<12-char-sha256>` so 82.7-bit bearer slugs never persist in container logs.

### 4.7 Worker Runtime (`worker/stepkit_worker/`)
- **Graceful Drain (`loop.py`, `__main__.py`)**: Signal handlers (`SIGINT`, `SIGTERM`) set `Worker._stop` via `loop.call_soon_threadsafe`. The stop flag is checked *only* at the top of each poll iteration, guaranteeing an already-claimed job finishes (`complete` or `fail`) before exit.
- **Structured Logging (`logs.py`)**: Emits single-line JSON records carrying `guide_id`, `stage`, `job_id`, and `duration_ms`.

### 4.8 Next.js 15 Web Player & Authoring Proxy (`apps/web/`)
- **CSP & Security Headers (`middleware.ts`)**: Generates a per-request cryptographic `nonce` via `crypto.randomUUID()`, injects `x-nonce`, and enforces `script-src 'self' 'nonce-{nonce}' 'strict-dynamic'`, `style-src 'self' 'nonce-{nonce}'`, `img-src 'self' {API_PUBLIC_BASE_URL}`, `frame-ancestors 'none'`, and `X-Frame-Options: DENY`.
- **SSR & Gesture Player (`app/g/[slug]/page.tsx`, `components/Player.tsx`)**: Renders the active step and `<img>` in the initial SSR response (`force-dynamic`). `Player.tsx` implements custom touch pinch-to-zoom (`MIN_SCALE=1`, `MAX_SCALE=4`), double-tap zoom (`2.5x`, guarded by `lastTouchAt` against compatibility mouse-click double-toggling), horizontal swipe navigation (`SWIPE_THRESHOLD_PX=48`, `SWIPE_AXIS_RATIO=1.3`), keyboard arrow navigation, and `window.history.pushState` / `popstate` synchronization for `?step=N` deep links and browser back-button behavior.
- **Same-Origin Streaming Proxy (`app/api/_internal/proxy.ts`)**: Streams `POST /api/guides` and `GET/PUT/POST /api/author/guides/{capability}[/selection|/retry]` to `API_BASE_URL` with `duplex: "half"`, rewriting upstream `Location: /author/...` headers to `/api/author/...`.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Repository & Codebase Footprint
- **Total Non-Lockfile Files**: 151 files, 22,333 lines (144 git-tracked files including `uv.lock` and `package-lock.json` at 24,546 lines).
- **Alembic Migrations**: 4 sequential revisions (`0001_initial.py`, `0002_guide_version_document.py`, `0003_pages_image_blob_key_index.py`, `0004_authoring_columns.py`).

### 5.2 Test Suites & Static Enforcement
All Python tests run via `pytest` (`asyncio_mode = "auto"`, `filterwarnings = ["error"]`) against real `postgres:16.4-alpine` containers managed by `testcontainers` in root `conftest.py` (never SQLite, because `SKIP LOCKED`, partial unique indexes, `ARRAY`, and regex `CHECK` constraints are Postgres-specific):
- **Root Suite (`tests/`)**:
  - `test_no_hosted_model_calls.py`: AST-level static guard failing if `stepkit_core`, `stepkit_api`, or `stepkit_worker` imports hosted-inference SDKs (`anthropic`, `openai`, `cohere`, `mistralai`, `google`, `vertexai`, `replicate`, etc.) or spells provider endpoints, and verifying `.env.example` sets `VLM_CLIENT=fixture`.
  - `test_infra.py`: Cross-checks `infra/docker-compose.yml` against `conftest.py` (`POSTGRES_IMAGE`), `PdfIngestor` (`MAX_PDF_BYTES`, `MAX_PIXELS`, `INGEST_TIMEOUT_SECONDS`), and `ApiSettings` (`MAX_CONCURRENT_UPLOADS`).
  - `test_dockerignore_binding.py`: Runs a real `docker build` to verify `.dockerignore` excludes `.git` and `data/`.
  - `test_upload_availability.py`: Timing-bounded availability probe against slow/chunked uploads (`0.25s` grace, `15s` deadline).
  - `test_web_stack_entrypoint.py`: Verifies `poe dev` enables `--profile web`, `next.config.ts` sets `output: "standalone"`, and `middleware.ts` enforces nonce-based CSP without `unsafe-inline`.
  - `test_environment.py`: Enforces `stepkit_core.domain` imports only Pydantic and stdlib.
- **Core, API & Worker Suites**:
  - `packages/core/tests/` (14 test modules + golden `guide_document.json`): Covers domain immutability, ports structural checks, `LocalBlobStore` symlink/atomic/charset guards, `PdfIngestor` memory-release weakref probes and PDF bombs, `StageRunner` transaction/redaction guarantees, `PostgresJobQueue` `SKIP LOCKED` concurrency and visibility timeouts, and schema migrations/downgrades.
  - `apps/api/tests/` (12 test modules): Covers upload streaming/rate/magic refusals, authoring capability & optimistic locking (`test_authoring.py`), blob scoping (`test_blob_scope.py`), public read concurrency bounds (`test_public_read_bound.py`), QR decoding round-trips (`test_qr.py`), access-log slug redaction (`test_access_log.py`), and security headers.
  - `worker/tests/` (4 test modules): Covers poll-loop survival, log correlation keys, and graceful `SIGTERM` drain resumability.
- **Frontend E2E (`apps/web/tests/player.spec.ts`)**: Playwright suite running against a production `next build` + `next start` server and live API at iPhone 14 viewport (`390x844`, `deviceScaleFactor: 3`, CDP multi-touch dispatch).
- **Recorded Local Benchmarks (from `.github/workflows/ci.yml` & `HANDOFF.md`, 2026-11-10)**:
  - `uv run ruff check .`: `0s` | `ruff format --check .`: `1s` | `mypy` (warm cache): `2s` (`~12s` cold).
  - `pytest --cov=packages/core/stepkit_core`: `106s` (`838 passed, 2 skipped`, `98.50%` line coverage on `stepkit_core` against a `70%` CI floor).
  - `PdfIngestor` 40-page manual: `2.5s` end-to-end rasterization.

### 5.3 CI/CD Pipeline & Container Resource Ceilings
- **GitHub Actions (`.github/workflows/ci.yml`)**: Runs on `push` to `main` and `pull_request` with `permissions: contents: read` and `UV_FROZEN: "1"` across two parallel jobs (`static`: ruff + mypy; `test`: pre-pulls `POSTGRES_IMAGE` parsed from `conftest.py`, runs `pytest` with `--cov-fail-under=70`, uploads `coverage.xml`).
- **Docker Compose Ceilings (`infra/docker-compose.yml`)**:
  - **`api`**: `mem_limit: 512m` (156 MiB measured idle RSS + 200 MiB worst-case 4 concurrent 25 MiB uploads × 2), `cpus: 1.5`, `pids_limit: 512` (132 idle tasks including `onnxruntime` pools), `read_only: true`, `tmpfs: ["/tmp"]`, `cap_drop: ["ALL"]`, `no-new-privileges:true`.
  - **`worker`**: `mem_limit: 768m` (151 MiB idle + 64 MiB `MAX_PDF_BYTES` + ~115 MiB 40 Mpx pixmap + PNG buffer), `cpus: 1.5`, `pids_limit: 512`, `stop_grace_period: 180s` (`120s` ingest timeout + `40s` uninterruptible C thread render + `20s` commit/complete), `read_only: true`, `tmpfs: ["/tmp"]`.
  - **`postgres`**: Bound strictly to `127.0.0.1:5432:5432`; deliberately omits `mem_limit` to avoid postmaster OOM-kills mid-transaction under default memory tuning.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

| Trade-off / Failure Mode | Root Cause & Architectural Context | Implemented Countermeasure & Residual Risk |
| :--- | :--- | :--- |
| **Postgres Polling Queue vs. Redis/Celery** | Polling (`1.0s` interval) adds minor latency and lacks a push wakeup. | Chosen so job claims and domain writes share one ACID transaction (`SELECT ... FOR UPDATE SKIP LOCKED`), eliminating lost wakeups and reducing operational footprint. |
| **No Visibility-Timeout Heartbeat (`extend`)** | `JobQueue` omits a heartbeat method; a stage exceeding `VISIBILITY_TIMEOUT` (5 min) is reclaimed by another worker. | `complete`/`fail` fence on `(claimed_by, claimed_at)`, stage outputs are idempotent per `(guide_id, stage)`, and `INGEST_TIMEOUT_SECONDS` (120s) + `stop_grace_period` (180s) bound worst-case execution below 5 minutes. |
| **Crash During Claim vs. Attempt Counting** | `claim` does not increment `attempts`; a worker killed mid-stage every time would reclaim until `VISIBILITY_TIMEOUT` forever without hitting `DEAD`. | Deliberate trade-off to avoid killing slow legitimate jobs after 3 restarts; mitigated by graceful `SIGTERM` drain (`loop.py`). |
| **Unauthenticated Capability Model & Residual DoS** | Phase 0 ships no user accounts or rate-limiting proxy. Four slow uploaders at `>= 128 KiB/s` or 15 slow readers can still saturate `upload_slots` / `public_read_slots`. | Bounded in-process semaphores, `128 KiB/s` upload floor, `1.0s` read wait, `503 Retry-After`, and isolated `health_engine` pool prevent cascading OOM or healthcheck failures. Full admission control requires an upstream reverse proxy. |
| **Blob Confirmation Oracle (Remediated)** | `/blobs/{key}` previously served any SHA-256 key in `LocalBlobStore`, allowing anyone holding a source PDF to confirm its upload via `GET /blobs/{sha256}`. | Remediated in commit `78863c6`: `/blobs/{key}` queries indexed `pages.image_blob_key` first and returns a uniform `404` for unreferenced digests (including `guides.source_blob_key`). |
| **User-Facing Error Denylist Boundary** | `summarise_failure` redacts DSNs/paths, but any exception setting `user_facing = True` publishes `str(exc)` verbatim on line 1. | Current user-facing exceptions (`UnprocessablePdf`, `DraftInvalid`) use module constants interpolating only ordinals/counts; future authors must preserve this invariant. |
| **Dual Mobile Players (`player_html.py` vs. `apps/web`)** | Phase 0 built an API-hosted HTML fallback (`D-032`) before the Next.js 15 player (`apps/web`) landed. | Both currently coexist and serve identical `GuideDocument` payloads; `PLAYER_BASE_URL` in `.env` selects which origin QR codes encode. |
