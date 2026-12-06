# TabTide

**Repository:** https://github.com/AdityaHegde712/TabTide.git  
**Workspace:** `C:\Users\hifia\Projects\PageNoteTaker`  
**Manifest Version:** 3 (`1.0.0`)  
**Current Branch:** `feat/wildcard-copy-actions`

## Overview

TabTide is a load-unpacked Brave/Chromium Manifest V3 browser extension for creating private, local notes tied to the exact full URL or wildcard URL pattern of the active tab. It has no runtime npm dependencies, no background service worker, no content scripts, no network calls, no telemetry, no search, and no sync/export.

## Architecture & Key Files

| File | Purpose |
| :--- | :--- |
| `manifest.json` | MV3 manifest (`permissions: ["activeTab", "storage"]`, popup `popup.html`, icon `assets/tabtide-icon.png`). |
| `popup.html` | Popup UI shell with list view (`#list-view`: This page + All pages), editor view (`#editor-view`), and delete confirmation modal (`#delete-confirmation`). |
| `popup.css` | Dark-mode (`#121212`) styling for the `400px`-wide popup, bounded textarea, and action buttons. |
| `popup.js` | Popup controller managing state (`currentUrl`, `editingId`, `entries`, `pendingDeletionId`, `saving`, `view`), URL support checks, CRUD actions, and clipboard copy. |
| `src/storage.js` | `PageNoteStore` class wrapping `chrome.storage.local` under key `page-note-taker:v1` (`STORE_VERSION = 1`), URL/pattern validation, wildcard matching (`matchesUrlPattern`), grouping (`groupEntries`), and newest-first sorting. |
| `src/clipboard.js` | `formatEntryForClipboard(entry)` helper formatting `${entry.url}\n\n${entry.text}`. |
| `package.json` | ES module config (`"type": "module"`), `npm test` (`node --test tests/spec/*.test.mjs`), `npm run test:ui` (`node tests/integration/popup-render.mjs`), and `playwright` (`^1.63.0`) devDependency. |

## Core Behavior & Constraints

- **Permissions & Privacy:** Requests only `activeTab` and `storage`. Reads the active tab URL only when the popup is opened; does not read page content or transmit data.
- **Storage:** Persists entries in `chrome.storage.local` under `page-note-taker:v1`. Each entry stores `id`, `url`, `text`, `created_at`, and `updated_at`.
- **Supported Pages:** Notes can only be created on `http:` and `https:` URLs (excluding direct `.pdf` paths). Internal browser pages, extension pages, and local files show an unavailable state for creation while keeping existing notes readable in **All pages**.
- **URL Patterns:** `isSaveableUrl` enforces non-empty strings up to `2048` characters with no whitespace. Patterns containing `*` are allowed; `matchesUrlPattern` escapes regex metacharacters and converts `*` to `.*` anchored with `^...$`.
- **Entry Actions:** Each entry supports opening in the editor, copying (`url` + two newlines + `text`), and deleting with a confirmation dialog.

## Verification & Git History

- **Automated Tests:** `npm test` runs `node --test tests/spec/*.test.mjs`; `npm run test:ui` runs `node tests/integration/popup-render.mjs` via Playwright.
- **Recent Commits:**
  - `2ba5a5d` — `docs: record V1.1 publication`
  - `5234a70` — `feat: add URL patterns and entry actions`
  - `c426b9e` — `docs: add clone instructions`
  - `a51393c` — `chore: enforce lf line endings`
  - `f158760` — `feat: add TabTide page notes extension`
