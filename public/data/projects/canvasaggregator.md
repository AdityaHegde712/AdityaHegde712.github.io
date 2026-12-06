# Better Canvas View (CanvasAggregator): Zero-Knowledge Session-Reusing Manifest V3 Academic Aggregator, Grading Dashboard, and Offline Deliverables Engine

## 1. Executive Summary & Problem Framing

### 1.1 The Operational Vacuum in Modern Learning Management Systems
Canvas LMS (Instructure) is the dominant enterprise Learning Management System across North American higher education institutions, including San Jose State University (SJSU). Despite its ubiquity, the native web client presents critical cognitive friction and operational inefficiencies for active engineering students, Instructional Student Assistants (ISAs), and Teaching Assistants (TAs):
1. **Fragmented Course Horizons**: Deadlines, quizzes, and discussions are distributed across disparate course silos, modules, and sub-pages. The native Canvas "To-Do" sidebar drops completed assignments, truncates future horizons, and frequently obscures high-priority deliverables that lack rigid container classifications.
2. **Submissions Without Actionable Context**: Students managing 4–6 concurrent graduate technical seminars must constantly cross-reference multiple syllabus calendars against assignment requirements, rubric specifications, starter repositories, and auxiliary datasets.
3. **The Grading Bottleneck for Course Staff**: Graduate teaching assistants and instructional student assistants (handling courses such as CMPE-257 Machine Learning) have no unified workspace. Reviewing unassigned or ungraded submissions requires navigating deep course menus into Canvas SpeedGrader on an assignment-by-assignment basis, resulting in alert fatigue and delayed student evaluation.
4. **Offline Isolation and Ephemeral Instructions**: Canvas assignments frequently embed vital instructions, dataset links, and starter notebooks within web-only rich-text markup. When students commute, travel, or experience campus connectivity dropouts, vital project instructions and embedded assets become inaccessible unless manually downloaded and organized tab by tab.

### 1.2 Core System Hypothesis & Technical Objective
`Better Canvas View` (`better-canvas-view` / `CanvasAggregator`) resolves these systemic inefficiencies by establishing a high-assurance, local-first Chrome Manifest V3 extension. 

The core engineering hypothesis posits that by **reusing the authenticated HTTP session of the host browser (`Brave`/`Chromium`) without requesting token generation or credentials**, an extension can query the official Canvas REST API directly under strict origin isolation (`https://sjsu.instructure.com/*`), normalize heterogeneous LMS entities into a transactional IndexedDB cache via Dexie.js, and provide a single-pane-of-glass desktop cockpit that guarantees:
- **Zero Credential Exposure**: Zero API keys, OAuth tokens, or passwords stored or handled.
- **Strict Read-Only Non-Invasive Safety**: Zero content script DOM injections, zero page scraping, zero mutating Canvas calls, and zero risk of accidental academic submissions.
- **Deterministic Temporal Partitioning**: Rigid Pacific-Time calendar bucketing across a 365-day observation window.
- **Role-Based Workspace Isolation**: Complete computational separation between student coursework aggregation and ISA/TA grading workflows.
- **Full-Fidelity Offline Deliverable Packaging**: An in-memory, client-side streaming engine that traverses rich HTML descriptions, resolves true attachment names via RFC 5987 `Content-Disposition` headers, downloads embedded binaries, rewrites DOM paths, and emits a structured `canvas_assignments_<YYYY-MM-DD>.zip` archive.

### 1.3 Intended Production Users & Runtime Topology
- **Primary Operators**: SJSU engineering students, graduate student researchers, and instructional teaching staff operating Chromium-based desktop browsers (Brave, Google Chrome).
- **Runtime Environment**: Manifest V3 service worker lifecycle coupled with a dedicated tab Options Dashboard (`chrome-extension://<extension-id>/options.html`), completely decoupled from external cloud infrastructure or analytics relays.
- **Operating Modes**:
  - *Automated Background Ingestion*: Wakeup via `chrome.alarms` every 60 minutes or browser startup (`runtime.onStartup`).
  - *Interactive Dashboard*: Reactive React 19 UI responding in real time to Dexie IndexedDB changes via `useLiveQuery`.
  - *ISA Command Center*: High-density two-column triage desk tracking `needs_grading_count` and persistent local TODO task trees.
  - *Batch Deliverable Exporter*: Client-side streaming pipeline utilizing `JSZip` to package full coursework packages into local disk files without backend round-trips.

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Pattern: Modular Browser-Extension Monolith
Better Canvas View is engineered as a modular, decoupled browser-extension monolith. The system enforces strict architectural boundaries across four distinct tiers:
1. **Network & Transport Boundary (`src/canvas/`)**: An unprivileged, origin-bounded HTTP client handling rate limits, exponential backoff, and pagination security.
2. **State Synchronization & Persistence Boundary (`src/sync/`, `src/storage/`)**: A serialized job runner managing atomic remote snapshot transactions and versioned IndexedDB tables via Dexie.
3. **Pure Domain Logic & Selectors (`src/domain/`, `src/dashboard/`)**: Pure, side-effect-free TypeScript transforms governing calendar classification, submission verification, and view filtering.
4. **Presentation & Extraction Engines (`entrypoints/options/`, `src/export/`)**: React 19 / Mantine 9 reactive dashboard and the client-side streaming archive packaging engine.

```mermaid
graph TD
    subgraph Browser Context [Brave / Chromium MV3 Runtime]
        User([User]) -->|Toolbar Click / Tab Open| OptionsPage[Options Dashboard Tab: options.html]
        Alarms[chrome.alarms: hourly-sync] -->|Trigger Alarm| SyncRuntime[SyncRuntime / Service Worker]
        Startup[chrome.runtime.onStartup] -->|Trigger Startup| SyncRuntime
        OptionsPage -->|Message: RUN_CANVAS_SYNC| SyncRuntime
    end

    subgraph Service Worker [entrypoints/background.ts]
        SyncRuntime -->|Enqueue Task| SyncService[SyncService: Serialized Queue]
        SyncService -->|HTTPS GET Request| CanvasClient[CanvasHttpClient]
    end

    subgraph Remote LMS [SJSU Canvas Server]
        CanvasClient -->|Cookie-Authenticated GET| CanvasAPI[Canvas REST API /api/v1/*]
        CanvasAPI -->|Paginated JSON & Headers| CanvasClient
    end

    subgraph Local Storage [Dexie IndexedDB: better-canvas-view Schema v2]
        SyncService -->|Atomic Snapshot Replacement rw transaction| DexieDB[(Dexie.js Storage Engine)]
        DexieDB -->|courses, agenda_items, announcements, isa_assignments| RemoteTables[(Remote Snapshot Stores)]
        DexieDB -->|course_preferences, item_states, isa_todos| LocalTables[(User State Stores)]
        DexieDB -->|sync_metadata| MetaTable[(Metadata Store)]
    end

    subgraph Presentation & Export [React 19 + Mantine 9 UI]
        RemoteTables & LocalTables & MetaTable -->|Dexie useLiveQuery| Selectors[Pure Domain Selectors]
        Selectors -->|Reactive Render| AppView[Dashboard: Agenda, ISA Tasks, Announcements]
        
        AppView -->|Trigger Export Mode| Downloader[CanvasDeliverableDownloader]
        Downloader -->|Direct Binary GET download_frd=1| CanvasAPI
        Downloader -->|HTML Markup & Resources| Localizer[HTML Localizer Engine]
        Localizer -->|Rewritten DOM & Relative Paths| ZipPackager[JSZip Master Packager]
        Downloader -->|ArrayBuffers: Images & Attachments| ZipPackager
        ZipPackager -->|Blob Stream| BrowserDownload[File Download: canvas_assignments_date.zip]
    end
```

### 2.2 Complete Technology Breakdown
- **Extension Framework**: WXT (`^0.21.4`) targeting Manifest V3 Chrome/Brave specification.
- **UI Framework & Design System**: React (`^19.2.8`), React DOM (`^19.2.8`), `@mantine/core` (`^9.5.2`), `@mantine/hooks` (`^9.5.2`).
- **Reactive Client Database**: Dexie.js (`^4.4.5`), `dexie-react-hooks` (`^4.4.0`), IndexedDB API (Schema v2).
- **Client-Side Compression**: `jszip` (`^3.10.2`) with Deflate level-6 compression.
- **Language & Compilation**: TypeScript (`^6.0.3`), Node.js 20+ runtime tooling, ES Modules.
- **Testing & Quality Infrastructure**: Vitest (`^4.1.11`), `@vitest/coverage-v8` (`^4.1.11`), jsdom (`^29.1.1`), `fake-indexeddb` (`^6.2.5`), Testing Library React (`^16.3.2`), Playwright (`^1.62.1`).
- **Linter & Code Hygiene**: ESLint 10 (`^10.9.0`), `typescript-eslint` (`^8.67.0`), Prettier 3 (`^3.9.6`).

### 2.3 Concrete Communication Protocols & Security Surface
- **Transport**: Standard HTTP/1.1 and HTTP/2 over TLS via browser-native `fetch`.
- **Inter-Process Communication (IPC)**: Chrome Extensions Message Passing API (`chrome.runtime.sendMessage` and `chrome.runtime.onMessage`).
- **Host Permissions (`wxt.config.ts`, `v0.3.0`)**:
  - `minimum_chrome_version`: `"116"`
  - `permissions: ["alarms"]`
  - `host_permissions: ["https://sjsu.instructure.com/*"]`
  - `content_security_policy`: `"extension_pages: script-src 'self'; object-src 'self'"`
- **Zero-Storage & Chrome Web Store Privacy Profile (`PRIVACY_POLICY.md`)**:
  - The extension declares *no* `cookies` permission.
  - The extension declares *no* `storage` permission (relying completely on sandboxed IndexedDB).
  - The extension declares *no* content script injection.
  - Zero external servers, analytics, or telemetry; users can wipe all local data at any time via **Settings -> Clear Data** or extension uninstall.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Network Ingestion & Pagination Traversal
The data ingestion pipeline activates through three distinct triggers: manual click in the options dashboard, browser startup, or periodic alarm execution.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Options Dashboard (React)
    participant Worker as Background Service Worker
    participant Sync as SyncService (Serialized Queue)
    participant Client as CanvasHttpClient
    participant LMS as Canvas REST API
    participant DB as Dexie IndexedDB

    UI->>Worker: sendMessage({ type: "RUN_CANVAS_SYNC" })
    Worker->>Sync: run("manual")
    Note over Sync: Enqueued to Promise tail; guarantees strict serial execution
    
    Sync->>Client: getAll("/api/v1/courses", { enrollment_state: "active", ... })
    loop Traversal Loop
        Client->>LMS: GET /api/v1/courses?...
        LMS-->>Client: 200 OK (JSON payload + Link Header)
        Client->>Client: Parse Link: rel="next"
        Note over Client: Enforce origin https://sjsu.instructure.com & /api/v1/ prefix
    end
    Client-->>Sync: Array<RawCourseObject>

    par For Each Enrolled Course
        Sync->>Client: getAll("/api/v1/courses/:id/assignments", { include: ["submission"], ... })
        Client->>LMS: GET /api/v1/courses/:id/assignments
        LMS-->>Client: 200 OK
        Sync->>Client: getAll("/api/v1/courses/:id/discussion_topics", { only_announcements: true, ... })
        Client->>LMS: GET /api/v1/courses/:id/discussion_topics
        LMS-->>Client: 200 OK
    and For TA/Instructor Enrollments
        Sync->>Client: getAll("/api/v1/courses/:id/assignments", { include: ["needs_grading_count"], ... })
        Client->>LMS: GET /api/v1/courses/:id/assignments (ISA)
        LMS-->>Client: 200 OK
    end

    Sync->>Sync: Validate complete payload set in memory
    Note over Sync: If any request throws error, abort write and retain prior snapshot
    
    Sync->>DB: database.transaction('rw', [stores...])
    Note over DB: Atomic write: bulkPut courses, agenda_items, announcements, isa_assignments, sync_metadata
    DB-->>Sync: Transaction Committed
    Sync-->>Worker: SyncResult { status: "success", counts, ... }
    Worker-->>UI: SyncResult Response
    DB--)UI: Dexie useLiveQuery fires -> UI updates reactively
```

### 3.2 In-Flight Data Transformation & Intermediate Representations
1. **Raw Course Ingestion**: Courses are fetched via `/api/v1/courses` with `include[]=term` and `include[]=enrollments`. The pipeline inspects the `enrollments` collection for `type: "ta" | "teacher"` or `role: "TaEnrollment"` to partition the course into `enrollment_type: "ta" | "student"`.
2. **Assignment Normalization**: Assignments are fetched per course. Standard assignments, Classic Quizzes, New Quizzes, and external LTI tools normalize into `AgendaItemRecord`. Graded discussion topics containing due dates are promoted to agenda items; undated discussions remain filtered.
3. **Submission State Determination**: The payload inspects `submission.workflow_state`, `submission.submitted_at`, and `submission.excused`. Work classified as complete is flagged with `is_complete: true`.
4. **Atomic Dexie Persistence**: All validated records are committed to IndexedDB within a single read-write transaction. Existing user preferences (custom notes, hidden flags, course visibility toggles) are cross-referenced so that newly discovered courses default to `enabled: true` while preserving all existing user edits.
5. **Reactive View Derivation**: Pure selectors evaluate the unified records, filter out hidden or disabled courses, evaluate current Pacific Time (`America/Los_Angeles`) boundaries, and sort items into deterministic date buckets.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Fixed-Origin Client & Privacy-Safe Transport (`src/canvas/client.ts`)
The Canvas client encapsulates transport security, resilient pacing, and zero-leakage error handling:
- **Strict Prefix and Origin Validation**: Initial paths must start with `/api/v1/`. Continuation URLs parsed from the HTTP `Link` header are rigorously validated against the origin (`https://sjsu.instructure.com`), prefix (`/api/v1/`), and must have empty `username` and `password` properties. Any off-origin, HTTP, or malformed URL aborts execution with an `invalid_response` error.
- **Bound Execution Context**: Dynamic fetch calls delegate to `(input, init) => globalThis.fetch(input, init)`. This prevents browser DOM environment failures (`Illegal invocation`) when passing method references across worker boundaries.
- **Retry Mechanics & Backoff**:
  $$\text{delay}(attempt) = \min\left(1000 \times 2^{\max(attempt - 1, 0)},\; 30000\right)\,\text{ms}$$
  If the upstream server returns a `Retry-After` header (either in integer seconds or HTTP-date format), the client calculates:
  $$\text{delay}_{\text{header}} = \min\left(\text{parsedSeconds} \times 1000,\; 30000\right)$$
  Bounded retries are triggered only on HTTP 429 (Too Many Requests) or HTTP $\ge 500$ (Internal Server Error) up to a hard ceiling of 3 attempts.
- **Privacy-Safe Classification**: Unauthenticated responses (HTTP 401, 403, HTML redirect pages) map to `auth_required`. Network dropouts map to `network_error`. Corrupt JSON or schema mismatches map to `invalid_response`. No user identifiers, auth tokens, or response payloads are logged or persisted.

### 4.2 Deterministic Pacific-Time Agenda Partitioning (`src/domain/agenda.ts`)
Canvas assignment due dates are delivered in UTC timestamps (ISO 8601). Converting these to local agenda buckets requires absolute adherence to the university's operating timezone (`America/Los_Angeles`) regardless of the operator's machine timezone.

The agenda engine uses `Intl.DateTimeFormat` with `timeZone: "America/Los_Angeles"` to extract the integer calendar triplet:
$$\mathcal{C}(\tau) = \langle Y_{\text{LA}}, M_{\text{LA}}, D_{\text{LA}} \rangle$$
Calendar day difference $\Delta_{\text{days}}$ between due date instant $\tau_{\text{due}}$ and reference instant $\tau_{\text{now}}$ is computed via UTC epoch day projection:
$$\Delta_{\text{days}} = \frac{\text{EpochDay}(\mathcal{C}(\tau_{\text{due}})) - \text{EpochDay}(\mathcal{C}(\tau_{\text{now}}))}{86{,}400{,}000\,\text{ms}}$$

```typescript
export function classifyDueAt(dueAt: string | null, now: Date = new Date()): AgendaBucket {
  if (dueAt === null) return "undated";
  const dueDate = parseValidDate(dueAt, "dueAt");
  const currentDate = parseValidDate(now, "now");
  const dayDifference = getCalendarDayDifference(
    getPacificCalendarDate(dueDate),
    getPacificCalendarDate(currentDate),
  );

  if (dayDifference < 0 || (dayDifference === 0 && dueDate < currentDate)) {
    return "overdue";
  }
  if (dayDifference === 0) return "today";
  if (dayDifference === 1) return "tomorrow";
  if (dayDifference <= 7) return "days_2_7";
  if (dayDifference <= 14) return "days_8_14";
  return "day_15_plus";
}
```
*Mathematical Invariant*: Every incomplete, enabled item is deterministically and mutually exclusively assigned to exactly one of the 7 ordered buckets: `overdue`, `today`, `tomorrow`, `days_2_7`, `days_8_14`, `day_15_plus`, or `undated`.

### 4.3 Dexie Schema v2 Database Architecture (`src/storage/database.ts`)
Storage is managed through eight dedicated IndexedDB stores partitioned into remote snapshots and persistent local user state:

```typescript
this.version(2).stores({
  courses: "&id, course_id, name, course_code, enrollment_type",
  agenda_items: "&id, course_id, due_at, item_type, is_complete",
  announcements: "&id, course_id, posted_at",
  course_preferences: "&id, enabled",
  item_states: "&id, hidden",
  sync_metadata: "&id, last_status, last_success_at",
  isa_assignments: "&id, course_id, due_at, needs_grading_count",
  isa_todos: "&id, completed, created_at",
});
```

| Store Name | Key Schema | Classification | Retention Semantics |
|---|---|---|---|
| `courses` | Primary key `&id` (`${courseId}:${courseId}`) | Remote Snapshot | Cleared and atomically replaced upon successful sync. |
| `agenda_items` | Primary key `&id` (`${courseId}:${assignmentId}`) | Remote Snapshot | Cleared and atomically replaced upon successful sync. |
| `announcements` | Primary key `&id` (`${courseId}:${announcementId}`) | Remote Snapshot | Cleared and atomically replaced upon successful sync. Filtered to 365 days. |
| `isa_assignments` | Primary key `&id` (`${courseId}:${assignmentId}`) | Remote Snapshot | Cleared and atomically replaced upon successful sync. Tracks `needs_grading_count`. |
| `sync_metadata` | Primary key `&id` (`"current"`) | Sync State | Singleton store tracking `last_status`, `last_attempt_at`, and `last_success_at`. |
| `course_preferences`| Primary key `&id` (`${courseId}:${courseId}`) | Local User State | **Preserved across sync**. Stores user course enablement toggles. |
| `item_states` | Primary key `&id` (`${namespace}:${courseId}:${objectId}`)| Local User State | **Preserved across sync**. Stores custom notes and hidden flags. |
| `isa_todos` | Primary key `&id` (UUIDv4) | Local User State | **Preserved across sync**. Dedicated checklist for TA/ISA task tracking. |

### 4.4 ISA Tasks Grading Dashboard (`src/dashboard/selectors.ts`)
To eliminate grading friction for teaching assistants, the extension introduces an autonomous ISA workspace isolated from student coursework:
- **Enrollment Filtering**: Courses are filtered strictly by `enrollment_type === 'ta'`. Student enrollments are completely blocked from this view to avoid metric contamination.
- **SpeedGrader Deep-Linking**: Derives direct URLs:
  $$\text{speedgrader\_url} = \text{https://sjsu.instructure.com/courses/}\{course\_id\}/\text{gradebook/speed\_grader?assignment\_id=}\{object\_id\}$$
- **Two-Tier Partitioning**:
  - `To Be Graded`: Assignments where `needs_grading_count > 0`.
  - `Grading Completed`: Historical records where `needs_grading_count === 0`.
- **Persistent Local Task Tracker**: An interactive, full-CRUD todo list (`isa_todos`) allowing assistants to pin grading reminders, student accommodations, or grading rubric notes that persist permanently across network syncs.

### 4.5 Assignment Deliverables Exporter & Offline Engine (`src/export/`)
The deliverable exporter enables one-click offline packaging of assignments, quizzes, and discussions:

```mermaid
graph TD
    Select[User Enters Selection Mode & Selects N Deliverables] --> Downloader[CanvasDeliverableDownloader]
    
    subgraph Download & Parse Loop [Concurrency Limit: 2]
        Downloader --> FetchDesc[Fetch Assignment / Quiz / Discussion JSON]
        FetchDesc --> ParseDOM[Parse Description HTML]
        ParseDOM --> ExtFiles[Extract Canvas /files/:id Links]
        ParseDOM --> ExtImgs[Extract Embedded img src Tags]
        
        ExtFiles --> CanonUrl[Canonicalize: /files/:id/download?download_frd=1]
        CanonUrl --> FetchFile[Stream Binary via globalThis.fetch]
        FetchFile --> ParseHeader[Extract Content-Disposition Header]
        ParseHeader --> RFC5987{RFC 5987 filename*?}
        RFC5987 -->|Yes| DecodeUTF8[Decode UTF-8 Encoded String]
        RFC5987 -->|No| DecodeStd[Parse Standard Quoted filename]
        DecodeUTF8 & DecodeStd --> Sanitize[Sanitize Filename & Deduplicate]
        
        ExtImgs --> FetchImg[Download Image Binary]
        FetchImg --> StoreImg[Save to attachments/images/image_N.ext]
        
        Sanitize --> LocalizeHTML[HTML Localizer Engine]
        StoreImg --> LocalizeHTML
        LocalizeHTML --> RewriteLinks[Rewrite Anchor hrefs & img src to Relative Local Paths]
        LocalizeHTML --> InjectCSS[Inject Embedded Responsive Typography & Dark Mode CSS]
    end

    LocalizeHTML --> Zip[JSZip Engine: DEFLATE Level 6]
    Sanitize --> Zip
    StoreImg --> Zip
    Zip --> MasterZip[Emit canvas_assignments_YYYY-MM-DD.zip]
    MasterZip --> Trigger[Trigger Browser Blob Download via Object URL]
```

- **RFC 5987 Content-Disposition Parser**:
  Canvas file links often feature generic anchor text like `"Download dataset here"`. To preserve accurate filenames, `parseContentDispositionFilename` decodes headers matching:
  ```regex
  filename\*=(?:UTF-8|utf-8)''([^;]+)
  ```
  falling back to standard:
  ```regex
  filename=(?:"([^"]+)"|([^;\s]+))
  ```
  If headers are missing, it falls back to anchor text, and finally to `file_${id}` with extension inferred from MIME `Content-Type`.
- **URL Canonicalization**: Replaces web preview links (`/files/12345?wrap=1`) with direct binary stream endpoints (`/files/12345/download?download_frd=1`).
- **Path Rewriting & Image Decoupling**: Extracts all `<img src="...">` pointing to Canvas origins, downloads their binary representations into `attachments/images/image_{n}.{ext}`, and modifies the DOM to point to relative local paths (`./attachments/images/image_1.png`).
- **Resilient Partial Fault Packaging**: If an individual file yields 404, network timeout, or permission failure, the exporter logs the failure into an in-memory issue ledger, continues processing remaining assets, and generates a root `export_report.txt` within the archive detailing all skipped files.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Comprehensive Automated Test Suite Verification
The codebase enforces an exhaustive test verification suite across unit, contract, DOM component, and browser end-to-end boundaries.

A full test suite run using Vitest (`v4.1.11`) with jsdom and fake-indexeddb demonstrates **100% pass rates across all 27 test suites**:

| Test Category | Suite File Path | Test Count | Execution Duration | Target System Verified |
|---|---|---|---|---|
| **Domain Logic** | `tests/spec/agenda.spec.ts` | 9 | 6 ms | Pacific Time day-boundary and bucket classification |
| **Domain Logic** | `tests/spec/submissions.spec.ts` | 9 | 6 ms | Complete, graded, excused, and submitted state machine |
| **Domain Logic** | `tests/spec/normalization.spec.ts` | 5 | 6 ms | Raw Canvas JSON to domain model transforms |
| **Domain Logic** | `tests/spec/omitted-grade-assignment.spec.ts` | 1 | 6 ms | Retention of work omitted from final grade |
| **Network & Transport** | `tests/spec/pagination.spec.ts` | 2 | 3 ms | Safe RFC 5988 continuation link extraction |
| **Network & Transport** | `tests/integration/canvas-client.test.ts` | 11 | 25 ms | Host restrictions, retry headers, 30s timeouts |
| **Network & Transport** | `tests/integration/security-boundaries.test.ts`| 1 | 4 ms | Blockade of off-origin or malformed Canvas URLs |
| **Storage & Persistence**| `tests/spec/storage-repository.spec.ts` | 3 | 37 ms | Atomic replacement and user state retention |
| **Storage & Persistence**| `tests/integration/sync-concurrency.test.ts` | 2 | 30 ms | Serialized Promise tail; zero race conditions |
| **Storage & Persistence**| `tests/integration/sync-service.test.ts` | 3 | 33 ms | Atomic multi-course transaction rollbacks |
| **Dashboard Selectors** | `tests/spec/dashboard-selectors.spec.ts` | 5 | 25 ms | Course filtering, title search, and bucket ordering |
| **Dashboard Selectors** | `tests/spec/dashboard-tweaks.spec.ts` | 5 | 28 ms | Heading suppressions and 365-day age cutoffs |
| **Hardening & Security** | `tests/spec/phase4-hardening.spec.ts` | 3 | 28 ms | Namespace collision isolation and hung fetch handling |
| **Hardening & Security** | `tests/spec/canvas-links.spec.ts` | 6 | 5 ms | Sanitization of target anchor hrefs |
| **Hardening & Security** | `tests/spec/announcement-text.spec.ts` | 2 | 29 ms | HTML-to-text plaintext conversion |
| **ISA Grading Desk** | `tests/spec/isa-normalization.spec.ts` | 4 | 7 ms | TA role detection and `needs_grading_count` parsing |
| **ISA Grading Desk** | `tests/spec/isa-selectors.spec.ts` | 3 | 26 ms | Separation of To-Be-Graded vs Grading-Completed |
| **ISA Grading Desk** | `tests/spec/isa-storage.spec.ts` | 3 | 36 ms | CRUD lifecycle of persistent `isa_todos` store |
| **ISA Grading Desk** | `tests/spec/isa-sync.spec.ts` | 1 | 23 ms | Ingestion of ISA assignments in background sync |
| **ISA Component** | `tests/component/isa-dashboard.test.tsx` | 1 | 1438 ms | Mantine 2-column workspace rendering and badge count |
| **Deliverables Engine** | `tests/spec/export-html-localizer.spec.ts` | 4 | 33 ms | Direct link canonicalization and relative DOM rewrites |
| **Deliverables Engine** | `tests/spec/export-canvas-downloader.spec.ts` | 9 | 47 ms | RFC 5987 header decoding, bound fetch execution |
| **Deliverables Engine** | `tests/spec/export-zip-packager.spec.ts` | 3 | 12 ms | Folder naming sanitization and JSZip packaging |
| **Deliverables Component**| `tests/component/export-dashboard.test.tsx`| 1 | 1089 ms | Selection mode toggles, check states, export progress |
| **Core UI Component** | `tests/component/dashboard.test.tsx` | 11 | 3262 ms | Manual refresh feedback, note saving, hide/restore |
| **Runtime Integration**| `tests/integration/sync-runtime.test.ts` | 3 | 10 ms | Alarm listener registration and startup invocation |
| **State Transitions** | `tests/spec/phase4-state-transition.spec.ts` | 1 | 3 ms | Verification of idempotent background initialization |
| **Total Test Suite** | **27 Files Tested** | **111** | **6.26 s (Test Runtime)** | **Zero Failures, Zero Warnings** |

### 5.2 Performance & Memory Constraints
- **Concurrency Control**: Deliverable downloads are throttled to a concurrency limit of 2 parallel requests to avoid triggering SJSU Canvas WAF or API rate limits (HTTP 429).
- **In-Memory Archive Construction**: Client-side ZIP generation via `jszip` utilizes Deflate level 6, providing optimal compression-to-latency tradeoffs on modern laptop hardware (sub-2s processing for typical course deliverables containing up to 50MB of PDFs, starter code, and images).
- **Background Worker Memory Footprint**: Service worker execution is fully ephemeral; memory is reclaimed as soon as the atomic IndexedDB commit completes and the worker becomes idle.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Architectural Trade-offs & Rejected Alternatives

```mermaid
graph LR
    subgraph Decision 1: Authentication
        A1[Session Re-use via Host Permissions] -->|Chosen: Zero Token Storage| R1((Production Architecture))
        A2[Canvas Personal Access Token] -->|Rejected: Severe Security Hazard| X1((Discarded))
        A3[Content Script DOM Scraping] -->|Rejected: Brittle & Breaches DOM Boundaries| X2((Discarded))
    end
    
    subgraph Decision 2: Cache Replacement
        B1[Atomic Snapshot Replacement] -->|Chosen: Consistency Guaranteed| R2((Production Architecture))
        B2[Incremental In-Flight Streaming] -->|Rejected: Partial Writes Poison Cache| X3((Discarded))
    end

    subgraph Decision 3: Deliverable Export
        C1[Client-Side JSZip In-Memory Stream] -->|Chosen: Local-First, Zero Backend| R3((Production Architecture))
        C2[Cloud Proxy Server Archiver] -->|Rejected: Privacy Breach & Data Hoarding| X4((Discarded))
    end
```

1. **Host-Permission Session Reuse vs. Personal Access Tokens**:
   - *Alternative*: Prompting users to generate a high-privilege Canvas Personal Access Token and storing it in `chrome.storage.local`.
   - *Trade-off*: Access tokens grant persistent, broad-scope access across the student's entire academic profile and can leak through extension storage compromises.
   - *Rationale*: Session reuse requires zero user configuration, operates strictly within the user's active browser lifetime, and naturally expires when the user logs out of SJSU Single Sign-On (SSO).
2. **Atomic Snapshot Replacement vs. Incremental Ingestion**:
   - *Alternative*: Updating individual courses or assignments as network responses arrive.
   - *Trade-off*: If course 1 succeeds but course 4 encounters a network drop or 401 Unauthorized, an incremental cache leaves the user with a broken, inconsistent state.
   - *Rationale*: Staging all records in memory and writing them within a single Dexie transaction guarantees that the local cache remains 100% complete and self-consistent. If any course query fails, the transaction is aborted and the previous valid snapshot is preserved.
3. **Pure In-Memory ZIP Packaging vs. Background Cloud Processing**:
   - *Alternative*: Relaying assignment URLs to an external cloud server to build and download the archive.
   - *Trade-off*: Externalizing downloads violates student data privacy (FERPA) and requires server infrastructure.
   - *Rationale*: Performing all HTTP streaming, DOM rewriting, and `jszip` compression within the client tab provides absolute data sovereignty with zero recurring infrastructure costs.

### 6.2 Failure Modes, Attack Surface & Built-in Countermeasures

| Vulnerability / Failure Mode | Root Trigger | System Countermeasure & Mitigation Strategy |
|---|---|---|
| **`Illegal invocation` DOM Error** | Fetch reference invoked without global execution scope | `CanvasDeliverableDownloader` explicitly wraps the transport function in `(input, init) => globalThis.fetch(input, init)`, binding execution to the window/worker context. |
| **API Continuation Hijacking** | Malicious or forged `Link` header returning external URL | `validateAbsoluteApiUrl()` validates that pagination targets strictly match `https://sjsu.instructure.com`, begin with `/api/v1/`, and contain no embedded HTTP basic auth credentials. |
| **Stale Snapshot Silent Drift** | Network outages during periodic background sync | `shouldShowStaleWarning` derives a warning badge if `last_status !== 'success'` or if `Date.now() - last_success_at > 2 hours`, alerting the user that cached deadlines may have shifted. |
| **Cross-Entity ID Collision** | Canvas assignment and announcement sharing identical numeric ID | `item-state-keys.ts` dynamically detects identical object IDs across stores and prefixes the local storage key with its entity namespace (`agenda:${id}` vs `announcement:${id}`). |
| **Unbounded Request Hangs** | Canvas API hanging without terminating TCP connection | `CanvasHttpClient` enforces an internal `AbortController` timeout bounded to 30,000 ms, settling stalled requests with a privacy-safe `network_error`. |
| **HTML Preview Wrapping on Files** | Canvas links serving web UI wrappers instead of files | The export engine parses anchor targets and rewrites `/files/:id` and `/files/:id?wrap=1` into canonical binary download endpoints: `/files/:id/download?download_frd=1`. |
| **Missing File Extensions** | Generic anchor text (`"click here"`) on linked files | `parseContentDispositionFilename` decodes server-provided RFC 5987 (`filename*=UTF-8''...`) headers to extract the exact server filename and extension, falling back to MIME-type deduction. |
| **Path Traversal in ZIP Folders** | Course names or assignment titles containing `/`, `\`, or `..` | `sanitizeDirectoryName` replaces all non-printable characters and directory separators (`/`, `\`, `:`, `*`, `?`, `"`, `<`, `>`, `|`) with safe underscores before constructing JSZip directory trees. |
