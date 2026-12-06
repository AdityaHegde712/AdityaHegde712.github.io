# Nexus: Agent Config Monorepo

**Repository:** https://github.com/AdityaHegde712/Nexus.git

## 1. Overview & Problem Framing

AI coding assistants—Google Antigravity, OpenAI Codex, and Anthropic Claude Code—each store global instructions, hooks, subagent definitions, and domain skills in separate home-directory trees (`~/.gemini/config/`, `~/.codex/`, `~/.claude/`). Without centralized version control, edits made in one harness or machine drift out of sync, while live runtime state (auth tokens, SQLite databases, caches, `.env` secrets) sits alongside portable configuration files.

Nexus solves this as a single-branch (`main`) configuration monorepo with a bidirectional PowerShell synchronizer (`sync.ps1`). It tracks portable rules, hooks, subagents, and skills across `agy/`, `codex/`, and `claude/` while explicitly filtering out credentials, runtime caches, and `.env` files.

---

## 2. Repository Architecture & Sync Pipeline

### Monorepo Layout

```text
Nexus/
├── .gitignore              # Excludes .env*, *.sqlite*, auth/token/credentials JSON, __pycache__
├── README.md               # Layout and sync.ps1 usage
├── sync.ps1                # Bidirectional repo <-> $HOME synchronizer
├── agy/                    # Maps to ~/.gemini/config/
│   ├── AGENTS.md
│   ├── USER_DECISION_PROFILE.md
│   ├── config.json
│   ├── hooks.json
│   ├── mcp_config.json
│   ├── scripts/            # bedtime_reminder.py, inject_user_profile.py, protect_env.py
│   └── skills/             # 23 domain skills
├── codex/                  # Maps to ~/.codex/
│   ├── AGENTS.md
│   ├── config.toml
│   ├── hooks.json
│   ├── hooks/              # inject_user_profile.py
│   └── skills/             # 6 domain skills
└── claude/                 # Maps to ~/.claude/
    ├── CLAUDE.md
    ├── settings.json
    ├── agents/             # developer.md, adversary.md
    ├── scripts/            # bedtime_reminder.py, inject_user_profile.py, protect_env.py
    └── skills/             # 9 custom skills + synced/ (14 platform skills)
```

### Bidirectional Synchronizer (`sync.ps1`)

`sync.ps1` synchronizes tracked files and directories between the repository and `$HOME` without translating formats across harnesses:

- **Parameters**:
  - `-Direction`: `'to-home'` (default) or `'from-home'`
  - `-Target`: `'all'` (default), `'agy'`, `'codex'`, or `'claude'`
  - `-DryRun`: prints `[DryRun] <src> -> <dst>` mappings without writing files
- **Mappings**:
  - `agy` <-> `~/.gemini/config`: files `AGENTS.md`, `config.json`, `hooks.json`, `mcp_config.json`, `USER_DECISION_PROFILE.md`; directories `scripts`, `skills`.
  - `codex` <-> `~/.codex`: files `AGENTS.md`, `config.toml`, `hooks.json`; directories `hooks`, `skills`.
  - `claude` <-> `~/.claude`: files `CLAUDE.md`, `settings.json`; directories `agents`, `scripts`, `skills`.
- **Filtering (`Copy-FilteredTree`)**: Recursively copies files while excluding `__pycache__` and `.system` directories, `.pyc`/`.pem` extensions, `credentials.json`, `token.json`, and `client_secret*.json`.

### Git History

- `5e78842` (`chore: reset main with monorepo layout for agy, codex, and claude`): Initialized the monorepo layout with `agy/`, `codex/`, `sync.ps1`, `.gitignore`, `README.md`, and `claude/.gitkeep`.
- `0f95874` (`feat: add claude config sync and populate claude/`): Populated `claude/` (`CLAUDE.md`, `settings.json`, `agents/`, `scripts/`, `skills/`) and added `claude` to `sync.ps1`.

---

## 3. Harness Configurations

### 3.1 Google Antigravity (`agy/`)

- **Global Rules (`agy/AGENTS.md`)**: Defines ADHD action-oriented communication directives (lead line 1 with concrete action, numbered steps, lists capped at 5 items, ~80% ASD-STE100 technical explanations) and universal directives (`.env` safety, 1–5 critique scale, prior art search, test immutability, detached background processes, UTF-8/LF encoding, `.agent-tasks/` consultation).
- **Decision Profile (`agy/USER_DECISION_PROFILE.md`)**: Comprehensive engineering heuristics across System Design & Architecture (including Windows `subprocess.run` via `asyncio.to_thread` guidance), Operations & TDD Execution, Execution & Evidence gates, Local UI/WebViews, CLI & Automation Tools, Code & Documentation Standards, Plan Version Labeling, and Workspace Preferences.
- **Settings (`agy/config.json`, `agy/mcp_config.json`)**: Plugin registry (e.g., `android-cli-plugin`, `google-antigravity-sdk`) and empty `mcpServers` map.
- **Lifecycle Hooks (`agy/hooks.json` + `agy/scripts/*.py`)**: Plain Python stdlib scripts reading JSON from `stdin` and emitting JSON to `stdout`:
  - `protect_env.py` (`PreToolUse` on file/command tools): Checks `PATH_KEYS` (`path`, `targetfile`, `absolutepath`, `searchpath`, `searchdirectory`, `directorypath`, `commandline`, `includes`, `excludes`). Permits `.env.example`/`.sample`/`.template`/`.test`/`.dist`/`.default` and returns `{"decision": "deny", ...}` for direct `.env` access.
  - `bedtime_reminder.py` (`PreToolUse` and `PreInvocation`): Checks `1 <= datetime.now().hour < 8`. On `PreToolUse` (detected via `toolCall`/`stepIdx`), returns `{"decision": "force_ask", ...}`; on `PreInvocation`, injects a `<bedtime_reminder>` `ephemeralMessage` via `injectSteps`.
  - `inject_user_profile.py` (`SessionStart`): Checks `parentConversationId` to skip subagents and injects a `<primary_session_directive>` `systemMessage` referencing `~/.gemini/config/USER_DECISION_PROFILE.md`.

### 3.2 OpenAI Codex (`codex/`)

- **Global Rules (`codex/AGENTS.md`)**: Concise rules covering `.env` safety, destructive git guards, smallest working change, a 2-attempt test/build failure stop cap, consulting `USER_DECISION_PROFILE.md` only for `architect`/design-review tasks, and ~80% ASD-STE100 communication.
- **Runtime Config (`codex/config.toml`)**: Configures `model = "gpt-6.1-terra"`, `model_reasoning_effort = "medium"`, `sandbox_mode = "workspace-write"`, `web_search = "live"`, `approvals_reviewer = "auto_review"`, `windows.sandbox = "elevated"`, trusted project paths, plugin/marketplace entries, and `node_repl`/`cua_repl` MCP servers.
- **Hooks (`codex/hooks.json` + `codex/hooks/inject_user_profile.py`)**: `SessionStart` hook (`startup|resume|clear|compact`, `additionalContextLimit: 1000`) emitting `hookSpecificOutput.additionalContext` pointing to `~/.gemini/config/USER_DECISION_PROFILE.md` for design reviews or `architect` tasks.

### 3.3 Anthropic Claude Code (`claude/`)

- **Global Rules (`claude/CLAUDE.md`)**: Enforces `.env` safety, destructive git guards, smallest working change, 2-attempt stop cap, `.agent-tasks/` and `USER_DECISION_PROFILE.md` consultation, and strict ASD-STE100 rules (maximum 18 words per sentence, active voice, one idea per sentence).
- **Runtime Config (`claude/settings.json`)**: Sets `model = "sonnet"`, `permissions.defaultMode = "auto"` with `deny: ["Read(**/.env)", "Edit(**/.env)"]`, `modelSettings` (`claude-sonnet-5-5` and `claude-opus-5-5` at `medium` effort), and hooks across `SessionStart`, `PreToolUse`, and `UserPromptSubmit`.
- **Hooks (`claude/scripts/*.py`)**:
  - `inject_user_profile.py` (`SessionStart`): Emits `hookSpecificOutput.additionalContext` pointing to `~/.gemini/config/USER_DECISION_PROFILE.md`.
  - `protect_env.py` (`PreToolUse` on `Read|Edit|Write|Bash|Grep|Glob`): Checks `tool_input` keys (`file_path`, `path`, `pattern`, `command`) and returns `permissionDecision: "deny"` for `.env` references.
  - `bedtime_reminder.py` (`PreToolUse` on `Edit|Write|Bash`, `UserPromptSubmit`): Between 01:00 and 08:00, returns `permissionDecision: "ask"` on `PreToolUse` and `additionalContext` on `UserPromptSubmit`.
- **Subagents (`claude/agents/`)**:
  - `developer.md` (`effort: medium`): Scoped implementation, relevant skill activation, test assertion integrity, 2-attempt `BLOCKED` stop cap, and no shell permission bypasses.
  - `adversary.md` (`effort: medium`): Bounded 1-round adversarial review, scoped verification only, blocking issues backed by `file:line` or source evidence, and an explicit `ACCEPT` gate.

---

## 4. Skills Inventory Across Harnesses

| Harness | Count | Skills |
| :--- | :--- | :--- |
| **Antigravity (`agy/skills/`)** | 23 | `architect`, `backend-engineering`, `clean-code`, `codebase-curator`, `data-engineer` (`profile_dataset.py`), `devops-iac`, `frontend-engineering`, `gdoc-publisher` (`md2gdoc.py`, `test_md2gdoc.py`, `pyproject.toml`), `git-workflow`, `handoff-writer`, `herdr-supervisor`, `humanize-report`, `jupytext-notebooks`, `ml-engineer`, `production-readiness-review`, `profile-heuristic-curator`, `project-orchestrator`, `research` (`validate_quote.py`), `slide-deck`, `test-driven-development`, `token-compressor` (`verify_tokens.py`), `ui-ux`, `webapp-testing` (`with_server.py`) |
| **Codex (`codex/skills/`)** | 6 | `architect`, `backend-engineering`, `clean-code`, `frontend-engineering`, `git-workflow`, `test-driven-development` |
| **Claude Code (`claude/skills/`)** | 9 custom + 14 synced | **Custom**: `architect`, `backend-engineering`, `clean-code`, `codebase-curator`, `frontend-engineering`, `git-workflow`, `production-readiness-review`, `research`, `test-driven-development`<br>**Synced (`synced/`)**: `built-in-browser`, `chrome-browser`, `computer-use`, `deep-research`, `docs`, `docx`, `google-workspace`, `import-memory`, `learn`, `morning`, `pdf`, `pptx`, `skill-creator`, `xlsx` |
