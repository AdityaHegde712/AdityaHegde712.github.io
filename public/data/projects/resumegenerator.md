# SUIT (ResumeGenerator): Automated Resume & Cover Letter Tailoring Engine

## 1. Executive Summary & Problem Framing

### 1.1 The Problem Space
In competitive technology hiring, generic resumes yield catastrophically low conversion rates when parsed by Applicant Tracking Systems (ATS) and evaluated by technical screening teams. Maximizing interview invitation rates demands customizing every bullet point, skill taxonomy grouping, and narrative framing specifically to the semantic requirements of each job posting. However, manual tailoring presents acute challenges:
- **Severe Time Overhead:** Manually tailoring an experience profile for dozens of concurrent applications consumes hours per application, creating an inverse relationship between application volume and customization fidelity.
- **Hallucination & Provenance Drift:** Users experimenting with generic LLM chat interfaces (e.g., ChatGPT web client) frequently suffer from uncontrolled LLM hallucinations where models invent ungrounded technical responsibilities, fabricate unverified metrics, or misrepresent organizational timelines.
- **Layout Instability & ATS Parsing Degradation:** WYSIWYG editors and consumer text processors generate non-standard document object trees, misaligned margins, and proprietary font encodings that corrupt when processed by industrial optical character recognition (OCR) or text extraction parsers (such as Sovren/Taleo/Greenhouse).
- **Privacy & Security Vulnerabilities:** Commercial resume SaaS platforms capture complete career biographies, employment compensation records, and personal contact vectors into multitenant cloud databases, raising data exposure risks.

### 1.2 System Hypothesis & Core Engineering Objective
**SUIT** (*System for Unified Information Tailoring*, repository root `ResumeGenerator`) is engineered as an on-premises, single-tenant, privacy-first career data management platform and automated document compiler. Its core engineering hypothesis is:

> *A developer's complete career biography can be curated once as an immutable, structured canonical repository. When paired with a deterministically bounded, multi-stage LLM generation pipeline executed under strict system prompts and structured JSON schema barriers, the system can synthesize an application-specific resume, an aligned cover letter, and a quantitative candidate-job fit analysis in under 60 seconds—producing publication-grade PDF artifacts without inventing facts or persisting transient data to external servers.*

### 1.3 Intended Production Users, Runtime Environments & Key Workflows
- **Primary Audience:** Software engineers, research scientists, systems architects, and technical professionals managing concurrent high-volume job applications across distributed platforms.
- **Runtime Environment:** Single-workstation execution. The system runs locally as a self-contained web service binding to `http://127.0.0.1:8000` via FastAPI and Uvicorn, serving an optimized React 19 single-page application (SPA), backed by an embedded SQLite database in Write-Ahead Logging (WAL) mode, interfacing with OpenAI's API through the user's personal encrypted API credentials.
- **Key Execution Workflows:**
  1. **Canonical Career Profile Ingestion:** Users maintain baseline profiles, work experiences, technical projects, academic credentials, and institutional involvement. An on-demand AI structuring assistant transforms raw unstructured bullet points and brain-dumps into structured database entities.
  2. **Automated Application Compilation:** The user supplies a raw job posting URL or pasted text block. An asynchronous multi-worker queue orchestrates a 5-barrier pipeline: skill/metadata extraction, semantic indexing and experience pruning, tailored achievement rewriting with keyword bolding, quantitative fit scoring, and ReportLab vector graphics PDF compilation.
  3. **Application Lifecycle Tracking:** Applications transition through a deterministic lifecycle state machine (`queued` $\rightarrow$ `running` $\rightarrow$ `completed` / `failed`), alongside a user-managed opportunity tracking stage (`generated`, `applied`, `interview`, `offer`, `rejected`).
  4. **Incremental Cover Letter Follow-Up:** A completed resume run preserves its complete execution context in an intermediate `session_data_dump.json`. Users can trigger asynchronous cover letter synthesis post-hoc, reusing intermediate state without repeating costly upstream extraction or tailoring steps.

---

## 2. Architecture & Technical Stack

```
 ┌────────────────────────────────────── The User's Workstation ──────────────────────────────────────┐
 │                                                                                                    │
 │   Browser Client                                  FastAPI Web Server (Uvicorn :8000)               │
 │   ┌─────────────────────────┐                     ┌────────────────────────────────────────────┐   │
 │   │ React 19 SPA            │                     │ Routers (/api)                             │   │
 │   │ - TanStack Query v5     │ ── HTTP /api/* ───► │ - auth, account, profile, entries          │   │
 │   │ - Tailwind CSS v4       │ ◄── JSON / SSE ──── │ - jobs, import_data, export                │   │
 │   │ - shadcn/ui + Radix     │                     └──────────────────────┬─────────────────────┘   │
 │   │ - SVG Dependency Graph  │                                            │                         │
 │   └─────────────────────────┘                     ┌──────────────────────▼─────────────────────┐   │
 │                                                   │ Service & Security Layer                   │   │
 │                                                   │ - Fernet Symmetric Key Encryption          │   │
 │                                                   │ - SessionBuilder (DB -> Pipeline DTOs)     │   │
 │                                                   │ - Fit Scorer (Weighted Core/Secondary)     │   │
 │                                                   └──────────────┬─────────────────────────────┘   │
 │                                                                  │                                 │
 │                                                   ┌──────────────▼─────────────────────────────┐   │
 │                                                   │ Asynchronous Job Runner                    │   │
 │                                                   │ - asyncio.Queue + N Workers (default 4)    │   │
 │                                                   │ - Rate-limited status flusher (<= 2 Hz)    │   │
 │                                                   └──────────────┬─────────────────────────────┘   │
 │                                                                  │                                 │
 │   Local File System & SQLite                      ┌──────────────▼─────────────────────────────┐   │
 │   ┌─────────────────────────┐                     │ CareerAdvisor & Core Engine                │   │
 │   │ backend/data/app.db     │ ◄── SQLAlchemy 2 ── │ - Pipeline Barriers (asyncio.gather)       │   │
 │   │ (WAL mode, FK enabled)  │                     │ - ReportLab PDF Vector Engine (Helvetica)  │   │
 │   │                         │ ◄── Raw Artifacts ─ │ - pypdf Metadata Cleaner & Header Injector │   │
 │   │ users/<uid>/jobs/<jid>/ │                     └──────────────────────┬─────────────────────┘   │
 │   └─────────────────────────┘                                            │                         │
 └──────────────────────────────────────────────────────────────────────────┼─────────────────────────┘
                                                                            │ HTTPS TLS 1.3
                                                                            ▼
                                                             ┌────────────────────────────┐
                                                             │ OpenAI Chat Completions API│
                                                             │ - gpt-5-nano / gpt-5-mini  │
                                                             └────────────────────────────┘
```

### 2.1 Architectural Pattern
The backend is structured around an **Asynchronous Modular Monolith** with clean decoupling between the web layer, the persistence layer, the job execution harness, and the document synthesis engine:
- **Web Interface Layer (`app/api/`):** RESTful endpoints handling session validation, request normalization, file downloads, and data streaming.
- **Service & Domain Abstraction Layer (`app/services/`):** Domain transformations, pipeline dependency graph reconstruction, catalog synchronization, and data mapping.
- **Core Processing Pipeline (`app/core/`):** A strictly decoupled, domain-pure pipeline (`CareerAdvisor`, `ResumeGenerator`, `Resume`, `CoverLetter`). This module has zero dependency on SQLAlchemy, HTTP primitives, or web request lifecycles; it consumes pure Python dictionaries and outputs disk artifacts.
- **Asynchronous Execution Harness (`app/services/job_runner.py`):** An in-process actor model utilizing `asyncio.Queue` and configurable background worker pools (`JOB_WORKERS=4`).

### 2.2 Complete Technology Breakdown
- **Backend Language & Runtime:** Python 3.12+ running on Uvicorn with asynchronous event loops.
- **Web Framework:** FastAPI 0.115+ utilizing Pydantic v2 for compile-time and runtime data validation.
- **Object-Relational Mapping (ORM):** SQLAlchemy 2.0 with type-annotated Declarative Mapped models.
- **Persistence:** SQLite 3 utilizing Write-Ahead Logging (`PRAGMA journal_mode=WAL`) and foreign key enforcement (`PRAGMA foreign_keys=ON`). Transparently swappable to PostgreSQL/Supabase via `DATABASE_URL`.
- **Cryptographic Subsystem:**
  - Password Hashing: `bcrypt` with random salt generation.
  - Secret Storage: Cryptography primitives via AES-128-CBC + HMAC-SHA256 (`Fernet`), with cipher keys derived from `APP_SECRET_KEY` via SHA-256 digests.
- **LLM Client & Orchestration:** Official `openai` Python SDK (v1.x) with cached connection pooling and prompt template interpolation.
- **Document Generation Engine:**
  - `reportlab` 4.2+: Programmatic canvas layout, flowable paragraphs, two-column split tables, and custom XML tag transformations.
  - `pypdf` 5.0+: Binary PDF post-processing, metadata injection, and `%PDF-1.3` specification header enforcement.
  - Custom Helvetica TrueType Font (`TTFont`) registration for cross-platform vector consistency.
- **Web Extraction:** `trafilatura` paired with `httpx` for resilient HTML scraping and boilerplate stripping.
- **Frontend Stack:**
  - Core: React 19, TypeScript 5.6, Vite 6.
  - Routing & State: `react-router` v6, `@tanstack/react-query` v5 for server-state synchronization with 2-second adaptive polling.
  - Design & Styling: Tailwind CSS v4, `shadcn/ui` component primitives built on Radix UI, `@fontsource-variable/inter`.
  - Iconography: `lucide-react`.

### 2.3 Concrete Communication Protocols & Contracts
- **Client-to-Server:** Standard REST over HTTP/1.1 or HTTP/2. Authentication is anchored via secure, signed session cookies managed by Starlette's `SessionMiddleware` (30-day lifetime).
- **Client Synchronization:** Adaptive client-driven polling over HTTP `GET /api/jobs`. When jobs reside in `queued` or `running` states, TanStack Query polls at a fixed $0.5\text{ Hz}$ frequency (every $2000\text{ ms}$), falling back to $30\text{ s}$ when dormant.
- **Job Status Streaming Contract:** The backend status callback serializes pipeline micro-events containing status text, timestamps, and emoji-encoded telemetry (`🔁` indicating phase entry, `✅` indicating phase completion).
- **External Network Egress:** Outbound HTTPS requests to `https://api.openai.com/v1/chat/completions` and `https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json` via asynchronous `httpx` client sessions.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Pipeline Sequence & Concurrency Graph
The compilation lifecycle executed by `CareerAdvisor` is partitioned into five sequential barriers. Within each barrier, independent tasks execute concurrently via `asyncio.gather`:

```mermaid
flowchart TD
    subgraph B0["Input Ingestion & Initialization"]
        URL["Posting URL / Raw Text"] --> SCRAPE["trafilatura Web Extraction"]
        SCRAPE --> JOB_DESC["Session Baseline Setup"]
        DB[(Local DB)] --> SESS_BUILD["SessionBuilder Ingestion"]
        SESS_BUILD --> POOLS["Experiences & Projects Pools"]
    end

    subgraph B1["Barrier 1: Extraction & Indexing"]
        JOB_DESC --> EXT_SKILL["extract_job_skills\n(ai_model)"]
        JOB_DESC --> EXT_COMP["extract_company_name\n(gpt-5-nano)"]
        JOB_DESC --> EXT_POS["extract_job_position\n(gpt-5-nano)"]
        POOLS --> BUILD_IDX["Build In-Memory Indexes\n(slug, title, skills, summary)"]
    end

    subgraph B2["Barrier 2: Selection & Fit Evaluation"]
        EXT_SKILL & BUILD_IDX --> SEL_EXP["select_relevant_experiences\n(Top 3 Slugs)"]
        EXT_SKILL & BUILD_IDX --> SEL_PROJ["select_relevant_projects\n(1 to 3 Slugs)"]
        EXT_SKILL & BUILD_IDX --> ASSESS_FIT["assess_fit\n(Core vs Secondary Overlap)"]
    end

    subgraph B3["Barrier 3: Tailoring & Skill Clustering"]
        SEL_EXP --> TAILOR_EXP["tailor_experience x N\n(5 bullets each with **bold**)"]
        SEL_PROJ --> TAILOR_PROJ["tailor_project x M\n(5 bullets each with **bold**)"]
        TAILOR_EXP & TAILOR_PROJ --> OVERLAP["generate_overlapping_skills\n(1-4 Functional Clusters)"]
    end

    subgraph B4["Barrier 4: Artifact Compilation"]
        OVERLAP --> RES_PDF["ReportLab Resume PDF Engine"]
        RES_PDF --> STAMP["pypdf Header & Metadata Sanitizer"]
        RES_PDF --> DUMP["session_data_dump.json"]
    end

    subgraph B5["Barrier 5: Optional Cover Letter"]
        JOB_DESC --> EXT_LOC["extract_job_location\n(gpt-5-nano)"]
        JOB_DESC --> EXT_HR["extract_hr_name\n(gpt-5-mini)"]
        EXT_LOC & EXT_HR & OVERLAP --> GEN_LETTER["generate_cover_letter_body\n(1-Page Professional Narrative)"]
        GEN_LETTER --> LET_PDF["Times-Roman Cover Letter PDF"]
    end

    B0 --> B1 --> B2 --> B3 --> B4
    B4 -.->|If Enabled or Follow-Up| B5
```

### 3.2 Granular Phase-by-Phase Execution Lifecycle

#### Phase 0: Request Ingestion & Data Marshalling
1. **Posting Ingestion:** The user submits a job application via `POST /api/jobs`. If a URL is supplied without text, `job_fetch.py` executes an asynchronous fetch with desktop browser user-agent headers (`Mozilla/5.0...`) and extracts the semantic document tree via `trafilatura`. If text content is under 300 characters, it triggers validation error `422`.
2. **Session Projection:** The `JobRunner` assigns an available worker task. The worker invokes `session_builder.build_session_data(db, user)`, translating relational tables into memory-efficient serialization transfer objects:
   - Profile fields are XML-escaped for ReportLab safety.
   - Contact rows are compiled into HTML hyperlink anchors.
   - Work history and projects are indexed into candidate pools with fallback short descriptions:
     $$\text{IndexText} = \text{short\_description} \lor \text{description}[:300] \lor \text{raw\_notes}[:300]$$

#### Phase 1: Posting Semantic Dissection (Barrier 1)
Three parallel tasks execute against OpenAI endpoints:
- `extract_job_skills`: Employs prompt `extract_skills_from_job_description.txt` with user-selected `ai_model` to isolate required technical proficiencies, architectural patterns, and domain competencies into a clean text block.
- `extract_company_name`: Executes via lightweight `gpt-5-nano` to extract the legal or operating entity name.
- `extract_job_position`: Executes via `gpt-5-nano` to extract the formal job title.

#### Phase 2: Algorithmic Entry Selection & Fit Assessment (Barrier 2)
The system feeds the extracted job skills, raw posting, and candidate pool index JSON representations into Barrier 2:
- `select_relevant_experiences`: LLM selects exactly the top 3 most relevant work experiences, returning comma-delimited unique identifier slugs.
- `select_relevant_projects`: LLM selects between 1 and 3 supporting technical projects, returning slugs.
- `assess_fit`: Executes concurrently using `assess_fit.txt` (if enabled in settings). Returns a structured JSON payload isolating `core` and `secondary` skill matches alongside explicit historical evidence references.

#### Phase 3: Targeted Achievement Rewriting & Skill Synthesis (Barrier 3)
- **Parallel Entry Tailoring:** For each selected experience and project, the system concurrently dispatches $N + M$ parallel LLM requests using `tailor_experience.txt` and `tailor_project.txt`. The model is instructed to output exactly five bullet points per entry highlighting measurable accomplishments relevant to the target job description. Keywords matching the target posting are wrapped in Markdown bold syntax (`**keyword**`).
- **Overlapping Skill Area Clustering:** `generate_overlapping_skills.txt` processes the target job skills, the selected experiences, and selected projects to generate 1 to 4 functional skill categories (e.g., "Distributed Systems", "Machine Learning Infrastructure") containing 3 to 10 verified skill elements.

#### Phase 4: Vector Graphics PDF Compilation & Metadata Sanitization (Barrier 4)
- ReportLab executes in an asynchronous thread (`asyncio.to_thread`), laying out custom Helvetica typographic flows, dynamic two-column tables with right-aligned dates, and XML-escaped bullet elements.
- The compiled binary is post-processed via `pypdf`:
  - Enforces the legacy `%PDF-1.3` specification byte sequence header on byte 0 to defeat automated ATS parser rejections caused by PDF 1.5+ object streams.
  - Reads a canonical Apple Pages metadata template from `assets/pdf_metadata/resume.json`, overwriting generator signatures and updating ISO 8601 timestamps.
- Dumps the complete intermediate runtime dictionary to disk at:
  $$\text{backend/data/users/}\{\text{user\_id}\}\text{/jobs/}\{\text{job\_id}\}\text{/session\_data\_dump.json}$$

#### Phase 5: Dynamic Cover Letter Synthesis (Barrier 5)
If requested (or triggered via post-hoc follow-up `POST /api/jobs/{id}/cover-letter`):
- `extract_job_location` (`gpt-5-nano`) and `extract_hr_name` (`gpt-5-mini`, defaulting to "Hiring Manager") resolve targeting details.
- `generate_cover_letter.txt` synthesizes a formal narrative connecting user achievements directly to the role requirements.
- `CoverLetter` renders a vector PDF formatted in standard corporate Times-Roman typography.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 CareerAdvisor Core & LLM Abstraction Layer
The LLM execution layer (`app/core/llm.py`) is engineered to minimize latency and memory overhead through global caching and connection pooling:
- **Connection Singleton Pooling:** The system caches active `OpenAI` client instances by API key in an internal registry (`_clients: dict[str, OpenAI]`), capped at 16 keys with an LRU eviction strategy. This avoids repetitive TCP handshakes and TLS renegotiation across concurrent calls.
- **Prompt Template Memoization:** Prompt files stored under `backend/app/prompts/` are loaded once via an `@lru_cache(maxsize=64)` function.
- **Placeholder Substitution:** Prompts utilize `<PLACEHOLDER>` tokens. `LLM.run(*placeholders)` enforces strict parity between slot counts and supplied parameter vectors using regex replacement:
  ```python
  prompt = re.sub(re.escape(_SLOT), lambda _m, v=value: str(v), prompt, count=1)
  ```
- **Robust Output Parsing:** LLM JSON responses are parsed using `parse_json_block()`, which strips Markdown code fences (````json ... ````) and performs regex substring extraction between the outer bounding `{` and `}` delimiters to tolerate conversational model preambles.

### 4.2 Candidate Fit Scoring Algorithm (`app/services/fit.py`)
Candidate qualification alignment is evaluated through a deterministic weighted scoring function that maps model-identified competencies to a normalized percentage:

#### Mathematical Formulation
Let $\mathcal{C}$ be the set of identified core competencies and $\mathcal{S}$ be the set of identified secondary competencies. Let $w_{\text{core}} = 2$ and $w_{\text{sec}} = 1$. The candidate's verified skills are subsets $\mathcal{C}_{\text{have}} \subseteq \mathcal{C}$ and $\mathcal{S}_{\text{have}} \subseteq \mathcal{S}$.

The total maximum weighted potential score $T$ and candidate acquired score $A$ are defined as:
$$T = w_{\text{core}} \cdot |\mathcal{C}| + w_{\text{sec}} \cdot |\mathcal{S}| = 2 |\mathcal{C}| + |\mathcal{S}|$$
$$A = w_{\text{core}} \cdot |\mathcal{C}_{\text{have}}| + w_{\text{sec}} \cdot |\mathcal{S}_{\text{have}}| = 2 |\mathcal{C}_{\text{have}}| + |\mathcal{S}_{\text{have}}|$$

The overall overlap percentage $P_{\text{overlap}}$ is computed as:
$$P_{\text{overlap}} = \begin{cases} \operatorname{round}\left(\frac{A}{T} \times 100\right), & T > 0 \\ 0, & T = 0 \end{cases}$$

The qualitative rating $R(P_{\text{overlap}})$ is mapped via discrete half-open intervals:
$$R(P) = \begin{cases} 
\text{"weak"}, & P < 35 \\ 
\text{"moderate"}, & 35 \le P < 55 \\ 
\text{"strong"}, & 55 \le P < 75 \\ 
\text{"very\_strong"}, & 75 \le P \le 100 
\end{cases}$$

#### Evidence Hygiene & Ordering
The module deduplicates skills case-insensitively and performs a stable sort placing verified skills ($\text{have} = \text{True}$) ahead of unverified requirements, generating an auditable summary string:
$$\text{Summary} = \text{"Matches } |\mathcal{C}_{\text{have}}| \text{ of } |\mathcal{C}| \text{ core skills and } |\mathcal{S}_{\text{have}}| \text{ of } |\mathcal{S}| \text{ secondary ones, } P_{\text{overlap}}\% \text{ overall."}$$

### 4.3 ReportLab Flowable Engine & PDF Normalization (`app/core/resume_pdf.py`)
The resume generation engine constructs vector-accurate PDF documents conforming strictly to single-page or two-page print layouts:
- **Font Face Initialization:** Custom Unicode Helvetica variants (`Helvetica`, `Helvetica-Bold`, `Helvetica-Oblique`, `Helvetica-BoldOblique`) are dynamically registered into ReportLab's global `pdfmetrics` registry from TrueType font assets.
- **Section Block Pagination Shielding (`KeepTogether`):** To prevent orphan section titles or split company blocks across physical pages, each logical section (`education`, `experiences`, `projects`, etc.) is assembled into an isolated sub-story and wrapped within a `KeepTogether` flowable block prior to appending to the master layout stream.
- **Hanging Indent Bullet Style:** List items utilize calibrated paragraph styling where `leftIndent = 24` and `bulletIndent = 12`, guaranteeing that multi-line wrapped bullet items align perfectly with the first-line text rather than bleeding below the bullet glyph.
- **Inline Markdown XML Conversion:** Tailored bullets containing `**bold**` tokens are escaped via `xml.sax.saxutils.escape()` before transforming bold markdown markers to ReportLab `<b>...</b>` tags. This ensures that arbitrary characters in job descriptions (such as ampersands, angle brackets, or quotation marks) cannot cause XML parser crashes.
- **Metadata Cleansing & Spec Normalization:** Following ReportLab document building, `clean_metadata()` utilizes `PdfReader` and `PdfWriter` to strip build environment timestamps and replace them with Apple Pages authoring tags. Finally, the raw file is reopened in binary read/write mode (`r+b`), rewriting the initial bytes directly to `%PDF-1.3\n` to ensure compatibility with conservative enterprise ATS engines.

### 4.4 Real-time Pipeline Dependency Graph Derivation (`app/services/pipeline_graph.py`)
Rather than maintaining brittle state-machine tables across distributed calls, the execution graph presented to the frontend is derived deterministically from the append-only `status_history` log:
- Status lines emitted by `CareerAdvisor` carry standard Unicode indicators: `🔁` denotes node execution commencement; `✅` denotes successful completion.
- Nodes with multiple parallel executions (`tailor_exp`, `tailor_proj`) maintain independent start and completion counters, surfacing real-time batch progress (e.g., `"2/3"` completed).
- When a job terminates in `failed` or `completed` states, any node remaining in the `running` state is automatically transitioned to `failed`, preventing visual deadlocks in the UI.

### 4.5 Data Ingestion & Schema Reconciliation Engine (`app/import_data/`)
The data import subsystem provides automated ETL capability for importing existing career data from legacy SQLite databases or arbitrary CSV dumps:
- **Encoding & Delimiter Sniffing:** Handles variable CSV encodings (UTF-8, Latin-1, CP1252) and auto-detects column delimiters (`,`, `;`, `\t`, `|`).
- **Fuzzy Levenshtein & Alias Matching:** `matcher.py` executes a multi-tiered column reconciliation algorithm:
  1. *Tier 1 (Exact):* Case-normalized column name equals field name or label.
  2. *Tier 2 (Alias):* Column name matches predefined alias sets (e.g., `company` $\leftarrow$ `["employer", "organization", "firm"]`).
  3. *Tier 3 (Fuzzy):* Evaluates string similarity ratios using `difflib.SequenceMatcher(None, col, target).ratio() \ge 0.8`.
- **Target Entity Scoring:** Tables are automatically classified as `experiences`, `projects`, `education`, or `involvement` using a weighted heuristic:
  $$\text{Score} = 10 \cdot N_{\text{hint\_hits}} + 5 \cdot \left(\frac{N_{\text{covered\_fields}}}{N_{\text{total\_fields}}}\right) + 2 \cdot \mathbb{I}(\text{required\_fields\_satisfied})$$

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Comprehensive Automated Test Suite
The codebase features a comprehensive automated testing suite built on `pytest`, located under `backend/tests/`:

| Test Suite Module | Target Subsystem | Coverage Scope & Assertions |
|---|---|---|
| `test_pipeline.py` | End-to-End Core Pipeline | Full job lifecycle with `FakeLLM`; validates slot counts across all prompt files, ReportLab PDF generation, metadata stamping, session dump serialization, fit evaluation, and cover letter follow-up runs. |
| `test_api.py` | FastAPI Router Layer | Authentication workflows, session cookie persistence, route-level authorization guards, multi-user isolation (404 leaks prevention), readiness verification. |
| `test_fit.py` | Scoring Mathematics | Bounded interval mapping ($<35, <55, <75, \le 100$), weighting multiplier invariants ($2 \times \text{core} + \text{secondary}$), evidence deduplication, null-handling. |
| `test_graph.py` | Pipeline Graph Parser | Emulation of interleaved status logs, multi-counter tracking for parallel tailoring tasks, failure state cascades. |
| `test_import.py` | Data Ingestion Pipeline | Delimiter detection, messy date string normalization, list string parsing, fuzzy column alignment, and bulk commit reconciliation. |
| `test_models.py` | OpenAI Model Catalog | Model family filtering, token price ingestion from LiteLLM and bundled fallbacks, cache expiration timings. |

### 5.2 Deterministic Mock Harness (`FakeLLM`)
To enable sub-second, zero-cost CI/CD pipeline verification, `test_pipeline.py` implements `FakeLLM`, which intercepts calls to OpenAI:
- **Slot Parity Verification:** Intercepts each prompt template and asserts:
  $$\text{count}(\text{"<PLACEHOLDER>"}) \equiv \text{len}(\text{placeholders})$$
  guaranteeing that schema modifications to prompts never result in template injection faults.
- **Malformed Reply Resilience:** Injects markdown-wrapped JSON payloads, trailing prose, and missing commas to prove parsing resilience across the parsing layer.

### 5.3 System Performance & Latency Characteristics
Measured on a standard development workstation (8-core x86_64, 16 GB RAM, local SQLite WAL):
- **Local Application Boot Time:** Uvicorn cold start to ready state in $< 1.2\text{ seconds}$.
- **End-to-End Pipeline Execution Time (Resume Only):**
  - Total HTTP latency across 10 OpenAI calls (dominated by network egress and LLM generation tokens): $\sim 35\text{--}55\text{ seconds}$ using `gpt-5-mini`.
  - ReportLab PDF compilation and metadata rewriting latency: $\sim 180\text{--}320\text{ ms}$.
- **Cover Letter Follow-Up Latency:** $\sim 8\text{--}15\text{ seconds}$ (reusing `session_data_dump.json`, requiring only 3 LLM calls).
- **Background Status Flush Rate:** Throttled to at most one database commit per $500\text{ ms}$ (`STATUS_FLUSH_SECONDS = 0.5`), preventing SQLite write-lock contention during burst operations.
- **Client Polling Overhead:** $0.5\text{ Hz}$ client query consumes $< 4\text{ ms}$ processing time per poll on the FastAPI event loop.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Architectural Trade-Off Analysis

| Architectural Decision | Chosen Implementation | Alternative Rejected | Engineering Rationale |
|---|---|---|---|
| **Queue Architecture** | In-process `asyncio.Queue` with worker tasks | Celery / Redis / RabbitMQ | SUIT is explicitly designed as a self-contained, zero-dependency desktop application. Introducing Redis or an external broker would require Docker or background daemons, severely degrading local installation simplicity (`./launch.sh`). |
| **Persistence Engine** | SQLite with WAL mode & Foreign Keys | PostgreSQL / MySQL | Eliminates external database administration. SQLite in WAL mode easily handles concurrent reads during background writes. SQLAlchemy models retain portability for cloud deployment via `DATABASE_URL`. |
| **API Key Storage** | Symmetric Fernet encryption using `APP_SECRET_KEY` | Plaintext database storage or cloud secrets vault | Balancing security and simplicity: API keys are protected against raw disk inspection while avoiding complex external key management services (KMS). |
| **Client Updates** | Adaptive HTTP Polling (2s active, 30s idle) | WebSockets / Server-Sent Events (SSE) | WebSockets introduce stateful connection management and proxy/firewall edge cases. Polling stateless REST endpoints allows seamless reconnection across application restarts without protocol renegotiation. |
| **PDF Generation Engine** | ReportLab programmatic flowables | Headless Chromium (Puppeteer / Playwright) | Headless browser PDF rendering requires a $\sim 300\text{ MB}$ browser binary download, high memory overhead ($> 500\text{ MB}$ RAM per render), and suffers from nondeterministic page-break artifacts. ReportLab generates exact mathematical vector geometries in $< 300\text{ ms}$ with negligible RAM usage. |

### 6.2 Failure Modes, Graceful Degradation & Defense-in-Depth

```mermaid
flowchart TD
    ERR["System Runtime Exception"] --> CHECK{Exception Type}
    
    CHECK -->|AuthenticationError / 401| E1["humanize_error:\n'OpenAI rejected the API key...'"]
    CHECK -->|RateLimitError / 429| E2["humanize_error:\n'Rate limit or quota reached...'"]
    CHECK -->|JSONDecodeError| E3["parse_json_block regex fallback\n-> If unrecoverable: Friendly retry guidance"]
    CHECK -->|Fit Assessment Failure| E4["assess_fit catches Exception\n-> Logs warning, returns None, skips graph node"]
    CHECK -->|Cover Letter Follow-up Error| E5["Isolate error to cover letter\n-> Preserve existing Resume PDF & mark complete"]
    CHECK -->|Server Crash / Restart| E6["_recover() on startup\n-> Scan queued/running jobs, reset state, re-enqueue"]
```

1. **Transient LLM Failures & Error Humanization:** Raw stack traces from the `openai` SDK are intercepted by `humanize_error()` in `job_runner.py`. Unhandled exceptions are translated into clear, actionable advice (e.g., distinguishing between invalid keys, insufficient quota, model deprecation, and connection timeouts).
2. **Advisory Task Isolation:** The fit assessment step (`assess_fit`) and entry background summarizer (`summarize_entry`) execute within isolated `try/except` boundaries. If an advisory model call fails or returns unparseable output, the failure is logged, the step is marked as skipped, and the critical path continues uninterrupted.
3. **Cover Letter Follow-Up Decoupling:** When a cover letter follow-up request fails, the parent job remains in the `completed` state with an explanatory warning flag. The previously compiled resume and session dump are preserved intact.
4. **Crash Recovery & Job Re-Queueing:** If the Uvicorn process is abruptly terminated while jobs are executing, `JobRunner._recover()` runs automatically during FastAPI startup lifespan initialization. It queries `Job.state.in_(("queued", "running"))`, resets orphaned `running` rows back to `queued`, appends an explanatory note to their status history, and re-enqueues them into the asyncio work pipeline.
5. **Data Protection & Multi-Tenant Boundary Enforcement:** Every database access layer executes through the `current_user` dependency, scoping all ORM operations strictly to the authenticated `user_id`. Attempting to access resources belonging to another user returns a clean `404 Not Found` rather than `403 Forbidden`, preventing resource identifier enumeration.
