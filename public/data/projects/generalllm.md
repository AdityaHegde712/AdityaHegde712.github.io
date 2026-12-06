# GeneralLLM: Local Windows Desktop & CLI Orchestrator for Ollama, Vision OCR, and Semantic Search

## 1. Executive Summary & Problem Framing

**GeneralLLM** is a lightweight, local-first Windows desktop application and headless CLI that provides a task-driven interface for GPU-accelerated local LLMs via **Ollama**, optional external OpenAI-compatible Vision/OCR APIs, and local utility scripts (Pandoc DOCX-to-Markdown conversion and embedding-based directory semantic search).

It solves three practical problems for local AI workflows on Windows:
1. **Zero-bloat local desktop UX**: Replaces heavy Electron/browser-tab workflows with a native `pywebview` window (`960x720`, dark `#121212` flat theme) backed by a single-page HTML/JS UI (`src/web/index.html`).
2. **Ephemeral prompt mutability + persistent task templates**: Users can select built-in tasks (`Summarize`, `Generation`, `OCR`) or custom tasks stored in `tasks.json`, edit the system prompt per execution without mutating the saved template, and route multimodal `OCR` requests to either local Ollama vision models or an external OpenAI-compatible Vision endpoint.
3. **Full CLI parity & local utility integration**: Every GUI capability—listing models/tasks, running tasks, managing custom tasks, converting `.docx` files via Pandoc, and running `all-minilm` directory semantic search—is exposed headlessly via `python -m src.cli`.

---

## 2. Architecture & Technical Stack

### 2.1 System Architecture Diagram

```text
+-------------------------------------------------------------------------+
|                           USER ENTRYPOINTS                              |
|  Start Menu (.lnk) -> run.bat -> pythonw -m src.app                     |
|  Terminal / Scripts           -> python -m src.cli                      |
+--------------------+----------------------------------+-----------------+
                     |                                  |
                     v                                  v
+----------------------------------+   +----------------------------------+
|  Desktop GUI (src/app.py)        |   |  Headless CLI (src/cli.py)       |
|  pywebview (960x720, #121212)    |   |  argparse + exit codes           |
|  src/web/index.html              |   +----------------+-----------------+
+----------------+-----------------+                    |
                 | window.pywebview.api                 |
                 v                                      |
+----------------------------------+                    |
|  API Bridge (src/api_bridge.py)  |<-------------------+
+--+-------------+--------------+--+
   |             |              |
   v             v              v
+------+   +-----------+   +----------------------------------------------+
| Task |   | Ollama    |   | Script Runner (src/script_runner.py)         |
| Mgr  |   | Client    |   |  - docx_to_md: Pandoc subprocess (-t gfm)    |
|      |   |           |   |  - semantic_search: src/semantic_search.py   |
+--+---+   +-----+-----+   +----------------------+-----------------------+
   |             |                                |
   v             v                                v
tasks.json   127.0.0.1:11434              Ollama /api/embed
             (/api/tags, /api/generate)   (all-minilm + lexical boost)
             OR External Vision OCR API
             (src/ocr_api_client.py -> /chat/completions)
```

### 2.2 Directory Layout

```text
GeneralLLM/
├── src/
│   ├── app.py               # pywebview desktop window launcher (960x720, min 800x600)
│   ├── api_bridge.py        # JS-to-Python bridge (tasks, models, OCR, scripts, folder picker)
│   ├── cli.py               # Headless CLI with full GUI parity
│   ├── ollama_client.py     # Stdlib urllib HTTP client for Ollama (/api/tags, /api/generate, /api/embed)
│   ├── ocr_api_client.py    # Stdlib urllib client for OpenAI-compatible Vision/OCR endpoints
│   ├── task_manager.py      # Built-in (Summarize, Generation, OCR) & custom tasks.json manager
│   ├── script_runner.py     # Local tool registry (docx_to_md, semantic_search)
│   ├── semantic_search.py   # Directory scanner, identifier normalizer, cosine + lexical ranker
│   └── web/
│       └── index.html       # Self-contained dark-mode SPA (Run Task, Extend Tasks, Scripts tabs)
├── tests/                   # 8 pytest modules (169 unit & integration tests)
├── scripts/
│   └── install_shortcut.ps1 # Windows Start Menu .lnk generator
├── .env.example             # Template for OCR_API_BASE_URL, OCR_API_KEY, OCR_API_MODEL
├── run.bat                  # 1-click Windows launcher (prefers pythonw)
└── tasks.json               # Persistent JSON store for user-defined custom tasks
```

### 2.3 Technical Stack & Dependencies
- **Runtime**: Python 3.13 (verified via `.pyc` bytecode and pytest execution).
- **Desktop Shell**: `pywebview` (`webview.create_window`).
- **Networking**: Python standard library `urllib.request`, `urllib.error`, `urllib.parse`, and `json` (zero third-party HTTP dependencies).
- **External Integrations**:
  - Local **Ollama** daemon (`http://127.0.0.1:11434`, `180.0s` timeout).
  - Optional OpenAI-compatible Vision/OCR API (`120.0s` timeout, configured via env vars or `.env`).
  - **Pandoc** CLI binary (resolved via `PANDOC_PATH`, `%LOCALAPPDATA%\Pandoc\pandoc.exe`, or `PATH`, `60s` timeout).
- **Testing**: `pytest` (v9.0.3).

---

## 3. End-to-End Execution Pipeline & Data Flow

1. **Application Startup**: `run.bat` launches `pythonw -m src.app` (falling back to `python -m src.app`). `src/app.py` instantiates `ApiBridge`, binds it to `webview.create_window(..., js_api=bridge, background_color="#121212")`, and loads `src/web/index.html`.
2. **Task & Model Discovery**: On load, the UI calls `ApiBridge` to fetch `TaskManager.list_tasks()` (merging `BUILTIN_TASKS` with `tasks.json`) and `OllamaClient.list_models()` (`GET /api/tags`).
3. **Task Execution (`Run Task` tab or `src/cli.py`)**:
   - The user selects a task, optionally edits the system prompt ephemerally in the UI (or passes `--system-prompt` in CLI), and provides text or an image.
   - Standard tasks dispatch to `OllamaClient.generate()` (`POST /api/generate` with `stream=False`).
   - `OCR` tasks can route either to a local multimodal Ollama model (`images=[base64]`) or to `OCRApiClient` (`POST /chat/completions` with `image_url` data URI).
4. **Local Scripts (`Scripts` tab or `src/cli.py`)**:
   - `docx_to_md`: Accepts a `.docx` path or base64 payload, writes a temporary file if needed, invokes `pandoc -f docx -t gfm --wrap=none`, and returns GitHub-Flavored Markdown.
   - `semantic_search`: Scans immediate directory entries (`os.scandir`), normalizes names, embeds the query and entry names via `OllamaClient.embed()` (`POST /api/embed`), and returns ranked Markdown results.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Proxy-Bypassing Stdlib HTTP Client (`src/ollama_client.py`)
- `_is_local_url()` checks if `base_url` hostname is in `{"127.0.0.1", "localhost", "::1"}`.
- `_open_request()` detects active system proxies via `urllib.request.getproxies()` and builds an isolated `urllib.request.build_opener(urllib.request.ProxyHandler({}))` so local Ollama requests never route through corporate/system HTTP proxies.
- `embed(model, texts)` validates that `embeddings` in `/api/embed` is a `list[list[float]]` (rejecting booleans/malformed payloads) and raises `OllamaAPIError` or `OllamaConnectionError` on failure.

### 4.2 Hybrid Semantic + Lexical Directory Search (`src/semantic_search.py`)
- **Entry Normalization (`normalize_entry_name`)**: Splits `camelCase`, `snake_case`, `kebab-case`, and punctuation into lowercase space-separated tokens (e.g., `myProject_v2.py` -> `my project v2 py`).
- **Scoring**: Computes cosine similarity (`cosine_similarity`) between the query embedding and each normalized entry embedding from `OllamaClient.embed(model="all-minilm", ...)`, then adds deterministic lexical boosts:
  - `_EXACT_TOKEN_BOOST = 0.15` for exact token overlap.
  - `_SUBSTRING_BOOST = 0.08` for substring matches.

### 4.3 Task Immutability & Storage Resilience (`src/task_manager.py`)
- `BUILTIN_TASKS` (`Summarize`, `Generation`, `OCR`) are deep-copied on init and protected against deletion or overwrite.
- `_load_custom_tasks()` gracefully handles missing or corrupted `tasks.json` files (logging a warning and returning `[]` if root JSON is not a list or entries lack `name`, `description`, `system_prompt`).

### 4.4 External Vision OCR Client (`src/ocr_api_client.py`)
- Resolves `OCR_API_BASE_URL`, `OCR_API_KEY`, and `OCR_API_MODEL` in priority order: explicit constructor arguments -> `os.environ` -> `.env` file parsed via `_parse_dotenv()` without mutating `os.environ`.

---

## 5. Verification, Metrics & Empirical Benchmarks

- **Test Suite Execution**: `pytest -q` executed against the repository passes **169/169 tests (100%) in 5.04s**.
- **Test Coverage Breakdown** across 8 test modules:
  - `tests/test_cli.py` (704 lines): CLI flags, aliases, model auto-resolution, ephemeral prompt overrides, exit codes.
  - `tests/test_api_bridge.py` (543 lines): JS bridge methods, validation, error translation, script execution.
  - `tests/test_ollama_client.py` (347 lines): Initialization, `/api/tags`, `/api/generate`, `/api/embed`, proxy bypass, error handling.
  - `tests/test_ocr_api_client.py` (214 lines): `.env` parsing, env precedence, Vision payload formatting, HTTP errors.
  - `tests/test_script_runner.py` (211 lines): Pandoc path resolution, DOCX-to-Markdown conversion, tool registry.
  - `tests/test_task_manager.py` (190 lines): Built-in task protection, `tasks.json` persistence, corrupted JSON resilience.
  - `tests/test_semantic_search.py` (174 lines): Directory scanning, identifier normalization, cosine similarity, lexical boosts.
  - `tests/test_launcher.py` (122 lines): `pywebview` window configuration, `run.bat` syntax, PowerShell shortcut script.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

| Trade-off / Failure Mode | Impact | Implemented Countermeasure |
| :--- | :--- | :--- |
| **System HTTP Proxy Interference** | Windows system proxies intercept `127.0.0.1:11434` calls, causing `502`/`URLError`. | `OllamaClient._open_request()` bypasses proxies via `ProxyHandler({})` for loopback hosts. |
| **Synchronous `urllib` (`stream=False`)** | Long generations block the worker call up to `180.0s` without token streaming. | Explicit `timeout=180.0` (Ollama) and `120.0` (OCR API) with `OllamaConnectionError` translation. |
| **Corrupted `tasks.json`** | Manual edits or partial writes could crash startup. | `_load_custom_tasks()` validates schema per item and falls back to `[]` with warning logs. |
| **Missing Pandoc Binary** | `docx_to_md` fails if Pandoc is not on `PATH`. | `resolve_pandoc_path()` checks `PANDOC_PATH`, `%LOCALAPPDATA%\Pandoc\pandoc.exe`, and `shutil.which("pandoc")`. |
| **Non-semantic Filenames** | Pure embeddings can miss exact short tokens in filenames. | `semantic_search.py` normalizes `camelCase`/`snake_case` and applies `+0.15` exact / `+0.08` substring boosts. |
