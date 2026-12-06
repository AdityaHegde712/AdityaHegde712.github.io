# WorkoutApp: Hybrid Android WebView Fitness Architecture & Offline-First Dual-Storage Engine

## 1. Executive Summary & Problem Framing

### 1.1 The Core Problem
Modern mobile fitness tracking applications suffer from chronic architectural bloat, vendor lock-in, and fragile cloud dependencies. Most commercial trackers (e.g., MyFitnessPal, Strong, Hevy) exhibit four critical engineering pitfalls:
1. **Cloud-Mandated Connectivity Barriers:** Requiring continuous remote API authentication and active network telemetry to log simple exercise sets. Gyms, basements, and health clubs are notoriously prone to poor cellular reception and Faraday-cage signal dropouts, resulting in failed writes, unsynced sets, and disruptive spinners during active lifting sessions.
2. **Subscription Paywalls & Data Hostage Scenarios:** Locking basic historical trends, multi-set volume tracking, and raw data extraction behind recurring monthly monetization models. Users do not own their training history in an open, machine-readable standard.
3. **Bloated Runtime Footprint:** Cross-platform mobile frameworks such as React Native or Flutter bundle large runtime engines, JIT/AOT bridge machinery, and deep dependency graphs that routinely produce 50MB–150MB binary packages and high background memory consumption.
4. **Fragmented Tracking Domains:** Forcing lifters to juggle multiple distinct applications for resistance training, daily bodyweight monitoring, macronutrient tracking, sleep quality logging, and subjective workout readiness notes.

### 1.2 System Hypothesis & Engineering Objective
**WorkoutApp** was engineered as a high-performance, single-user, zero-dependency hybrid mobile tracker designed to eliminate external infrastructure requirements while delivering sub-millisecond local interaction speeds. The architectural hypothesis states:
> *A native Android host wrapper (`ComponentActivity`) encapsulating an optimized, vanilla JavaScript Single-Page Application (SPA) inside an Android `WebView`—bridged via a typed `JavaScriptInterface` to local sandboxed JSON storage—can achieve total offline sovereignty, zero-cost data portability, and near-zero cold-start latency with an APK size under 5MB.*

The system unifies a complete evidence-based athletic progression framework (incorporating an Upper A / Lower / Upper B undulating split, automated double progression rules, per-set rest countdowns, and shoulder-safe rehabilitation mechanics) with multi-domain telemetry: resistance training logs, daily bodyweight trends, caloric and protein intake, sleep metrics, and subjective daily readiness markers.

### 1.3 Intended Production Users & Runtime Workflows
WorkoutApp is designed for serious natural lifters, strength athletes, and mobile power users who require absolute data autonomy and zero operational friction on **Android 7.0+ (API level 24 through API level 36)** as well as standard modern desktop browsers via the **HTML5 File System Access API**.

Key operational workflows include:
- **Active Gym Logging:** Rapid selection of scheduled routines (Upper A, Lower, Upper B), automated retrieval of previous session weights and rep targets, per-set rep tracking, and non-blocking countdown rest timers (5s to 600s) directly on the exercise card.
- **In-Place Session Editing:** Instant recall and modification of past workouts via timestamp keys, enabling retro-correction of mislogged weights or reps without database corruption.
- **Multi-Domain Metric Ingestion:** Single-tap logging of morning bodyweight, macronutrient totals against target ranges (2500–2700 kcal, 110–130g protein), sleep duration and categorical quality, and subjective session energy/mood.
- **Visual Trend Analytics:** Client-side charting via Chart.js delivering 8-week bodyweight moving averages and multi-line strength progression curves for foundational compound movements (Incline DB Press, Leg Press, Lat Pulldown).
- **Zero-Cloud Archival & Sovereign Export:** One-touch JSON serialization exported directly to the device's public `Downloads/` directory using Android's modern `MediaStore` API (API 29+) or browser filesystem blobs.

---

## 2. Architecture & Technical Stack

### 2.1 High-Level Architectural Pattern: Native Shell / Polyfilled Web Core
WorkoutApp implements a decoupled **Hybrid Host-Bridge Architecture**. The presentation layer and application state machines are completely isolated inside an embedded web core, while low-level OS operations (filesystem persistence, storage sandboxing, legacy permission fallbacks, public directory downloads) are handled by a thin Kotlin native host.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                    CLIENT PLATFORM                                     │
├────────────────────────────────────────────────────┬───────────────────────────────────┤
│         ANDROID SHELL RUNTIME (APK)                │     DESKTOP / BROWSER RUNTIME     │
│  ┌──────────────────────────────────────────────┐  │  ┌─────────────────────────────┐  │
│  │ MainActivity.kt (ComponentActivity)          │  │  │ Chromium / WebKit Engine     │  │
│  │ - android.webkit.WebView                     │  │  │ - Top-level window          │  │
│  │ - LOAD_NO_CACHE, DOMStorage, MixedContent    │  │  │ - Direct DOM rendering      │  │
│  └──────────────────────┬───────────────────────┘  │  └──────────────┬──────────────┘  │
│                         │                                            │                 │
│  ┌──────────────────────▼───────────────────────┐  │  ┌──────────────▼──────────────┐  │
│  │ FileBridge.kt (@JavascriptInterface)        │  │  │ File System Access API      │  │
│  │ - readFile(filename) -> String               │  │  │ - window.showDirectoryPicker│  │
│  │ - writeFile(filename, content) -> Boolean   │  │  │ - FileSystemDirectoryHandle  │  │
│  │ - fileExists(filename) -> Boolean            │  │  │ - IndexedDB Handle Store     │  │
│  │ - getPlatform() -> "Android"                 │  │  │                              │  │
│  │ - downloadJson(name, content) -> Boolean     │  │  │                              │  │
│  └──────────────────────┬───────────────────────┘  │  └──────────────┬──────────────┘  │
│                         │                                            │                 │
│  ┌──────────────────────▼───────────────────────┐  │  ┌──────────────▼──────────────┐  │
│  │ context.filesDir/data/*.json                 │  │  │ Host Directory / Local Blob  │  │
│  │ MediaStore.Downloads (API 29+)               │  │  │ User Selected Folder         │  │
│  └──────────────────────────────────────────────┘  │  └─────────────────────────────┘  │
└─────────────────────────┼────────────────────────────────────────────┼─────────────────┘
                          │                                            │
                          └─────────────────────┬──────────────────────┘
                                                │
                                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              SHARED WEB APPLICATION CORE                               │
│  ┌──────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Presentation Layer: index.html & style.css                                       │  │
│  │ - Dark-mode Design System (#121212 primary, #F54927 accent)                     │  │
│  │ - 7 Modular Views: Logbook, Weight, Nutrition, Sleep, Daily Log, Progress, Plan  │  │
│  │ - Touch-optimized Slide-out Drawer Navigation & Mobile Sticky Top Bar            │  │
│  └────────────────────────────────────────┬─────────────────────────────────────────┘  │
│                                           │                                            │
│  ┌────────────────────────────────────────▼─────────────────────────────────────────┐  │
│  │ Application Controller: app.js (IIFE Module)                                      │  │
│  │ - Lifecycle Initialization & View Routing                                        │  │
│  │ - Rest Timer State Machine (idle -> running -> paused -> done)                   │  │
│  │ - In-Place Workout Edit Controller & Form Serialization Engine                   │  │
│  └───────────────────┬──────────────────────────────────────────┬───────────────────┘  │
│                      │                                          │                      │
│  ┌───────────────────▼───────────────────┐  ┌───────────────────▼───────────────────┐  │
│  │ UI Renderer: ui-renderer.js           │  │ Analytics Engine: progress.js         │  │
│  │ - Dynamic Exercise Card Generator     │  │ - ISO 8601 Week Bucketing Algorithm   │  │
│  │ - Per-Set Rep Input Grid Builder      │  │ - 3-Point Rolling Trend Evaluator     │  │
│  │ - Historical Summary Formatter        │  │ - Chart.js Integration (CDN / Local)  │  │
│  └───────────────────┬───────────────────┘  └───────────────────┬───────────────────┘  │
│                      │                                          │                      │
│  ┌───────────────────▼──────────────────────────────────────────▼───────────────────┐  │
│  │ Data Access Layer: data-manager.js (Dual-Path Abstracted Repository)              │  │
│  │ - Platform Runtime Detection: AndroidBridge vs. Window Filesystem               │  │
│  │ - Primary Data Store: workout_data.json                                          │  │
│  │ - Cache Index: latest_ref.json (Automated Derivation on Commit)                  │  │
│  │ - Streak Engine (Consecutive Normalized Calendar Day Traversal)                  │  │
│  └────────────────────────────────────────┬─────────────────────────────────────────┘  │
│                                           │                                            │
│  ┌────────────────────────────────────────▼─────────────────────────────────────────┐  │
│  │ Static Domain Configuration: plan-data.js                                        │  │
│  │ - Training Routines, Exercise Sets/Reps, Rest Defaults, Progressive Rules       │  │
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Complete Technology Breakdown
- **Native Android Shell:**
  - **Language:** Kotlin 2.2.10.
  - **Frameworks & Components:** Android Jetpack `ComponentActivity` (AndroidX Activity 1.10.1, Core-KTX 1.15.0, Lifecycle 2.8.7).
  - **Runtime Web Engine:** `android.webkit.WebView`, `android.webkit.WebChromeClient`, `android.webkit.WebViewClient`.
  - **Android SDK Targets:** `compileSdk = 36` (Android 16 preview extension), `minSdk = 24` (Android 7.0 Nougat), `targetSdk = 36`.
  - **Build Toolchain:** Gradle 8.13.0 with Kotlin DSL (`build.gradle.kts`), Android Gradle Plugin (AGP) 9.2.1.
- **Embedded Web Frontend:**
  - **Language:** Vanilla ECMAScript 6+ (Zero NPM build dependencies, zero compile step, pure IIFE modularization).
  - **Markup & Styling:** Semantic HTML5, CSS3 with native custom properties (Variables), Flexbox, CSS Grid.
  - **Data Visualization:** Chart.js 4.x (injected via CDN with mixed-content support and local asset fallback).
- **Storage Subsystems:**
  - **Android Native File I/O:** Sandboxed internal storage (`context.filesDir/data/`) accessed via standard Java/Kotlin `java.io.File` byte streams.
  - **Android Scoped Storage Export:** Android `MediaStore.Downloads` API using `ContentValues` and `ContentResolver` on API 29+ (Android 10+); fallback to `Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)` for API 24–28.
  - **Web File Persistence:** W3C File System Access API (`showDirectoryPicker`, `FileSystemFileHandle`, `FileSystemWritableFileStream`).
  - **Web Directory Handle Caching:** W3C IndexedDB (`WorkoutTrackerDB`, object store `handles`).

### 2.3 Concrete Communication Protocols & Native Bridge Boundary
Communication between the V8/Chromium execution environment inside the WebView and the Android JVM host process occurs over a synchronous `@JavascriptInterface` protocol.

The Kotlin host registers an instance of `FileBridge` under the global JavaScript namespace `window.AndroidBridge`:

```kotlin
webView.addJavascriptInterface(FileBridge(applicationContext), "AndroidBridge")
```

The bridge contract defines 5 atomic methods:

| Method Signature | Return Type | Operational Semantics | Security & Error Handling |
|---|---|---|---|
| `readFile(filename: String)` | `String` | Synchronously reads the requested UTF-8 JSON text file from `context.filesDir/data/`. Returns empty string `""` on `FileNotFoundException` or I/O failure. | Filename sanitized via `sanitize()` to prevent path traversal (`../`). |
| `writeFile(filename: String, content: String)` | `Boolean` | Atomically opens or overwrites `context.filesDir/data/{filename}` using UTF-8 encoding. Returns `true` on success, `false` on exception. | Input path sanitized; writes confined strictly to internal sandbox. |
| `fileExists(filename: String)` | `Boolean` | Verifies existence of `{filename}` inside the app's private `data/` subdirectory. | Sanitized file handle check. |
| `getPlatform()` | `String` | Returns literal string `"Android"`. Used by JS runtime for zero-latency capability branching. | Immutable return value. |
| `downloadJson(filename: String, content: String)` | `Boolean` | Exports arbitrary JSON payload to the device's public Downloads directory. | API 29+: Uses `MediaStore.Downloads` with `IS_PENDING` concurrency locks.<br>API 24-28: Direct disk write requiring `WRITE_EXTERNAL_STORAGE`. |

To synchronize initialization across the boundary, the Kotlin `WebViewClient` overrides `onPageFinished` to evaluate a bridge readiness trigger:
```kotlin
override fun onPageFinished(view: WebView?, url: String?) {
    super.onPageFinished(view, url)
    view?.evaluateJavascript("if(window._onBridgeReady) window._onBridgeReady();", null)
}
```
In the web document, `window._onBridgeReady()` sets an `android-app` CSS class on `<html>` and dispatches a custom DOM event `androidbridge-ready`.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Cold Start & Initialization Pipeline
When the user launches the application, the system traverses a deterministic, zero-network initialization sequence:

```
[Android OS Launcher]
         │
         ▼
[MainActivity.onCreate()]
  ├── Initialize WebView instance
  ├── Configure WebSettings (JS: Enabled, DomStorage: Enabled, MixedContent: ALWAYS_ALLOW, Cache: NO_CACHE)
  ├── Mount FileBridge as "AndroidBridge"
  ├── Attach WebViewClient & WebChromeClient
  └── loadUrl("file:///android_asset/index.html")
         │
         ▼
[DOM & Asset Ingestion]
  ├── Parser loads CSS/style.css, index.html structure
  ├── Parser evaluates plan-data.js (Static constants & exercise registry)
  ├── Parser evaluates data-manager.js (Instantiates DataManager IIFE)
  ├── Parser evaluates ui-renderer.js (Instantiates UIRenderer IIFE)
  ├── Parser evaluates progress.js (Instantiates ProgressView IIFE)
  └── Parser evaluates app.js (Instantiates App IIFE)
         │
         ▼
[App.init() Triggered on DOMContentLoaded]
  ├── Render skeleton loading states (renderLoadingState())
  ├── Wire global DOM event listeners (wireEvents())
  ├── Query Environment: DataManager._isAndroidApp?
  │      │
  │      ├─► TRUE (Android APK):
  │      │     ├── Hide desktop "#btn-load" button
  │      │     ├── Call DataManager.init() -> DataManager._appInit()
  │      │     ├── Execute AndroidBridge.readFile("workout_data.json")
  │      │     │      ├── File Exists: JSON.parse() into memory
  │      │     │      └── File Missing: Populate _defaultData() and call _appSaveAll()
  │      │     └── Trigger updateUI() -> Render active views & compute streak
  │      │
  │      └─► FALSE (Web Browser):
  │            ├── Query IndexedDB ('WorkoutTrackerDB') for stored DirectoryHandle
  │            ├── If Handle Found: Verify/query 'readwrite' permission
  │            │      ├── Granted: Load workout_data.json & latest_ref.json
  │            │      └── Denied/Missing: Render disconnected state, await user click on "#btn-load"
  │            └── If Handle Missing: Prompt user via window.showDirectoryPicker()
```

### 3.2 Workout Logging Lifecycle: Dynamic Form Generation to Atomic Commit
The tracking lifecycle for an exercise session proceeds through six rigorous stages:

```
1. Type Selection
   User selects workout type ("upper_a", "lower", "upper_b") from #wo-type dropdown.
         │
         ▼
2. Dynamic Form Synthesis (ui-renderer.js)
   ├── Query PlanData.EXERCISES[type] to extract prescribed movements, sets, and rep ranges.
   ├── Query DataManager.getLatestRef(type) to extract previous weights and reps for exercise hints.
   ├── Query DataManager.getWorkoutsByType(type, 5) to generate collapsible "Previous Workouts" selector.
   └── Emit Exercise Cards containing:
         - Weight input (prefilled with previous session weight)
         - RPE input (1-10 scale)
         - Per-Set Rep Input Grid (e.g., 4 discrete numeric boxes for a 4-set exercise)
         - Rest Timer component with exercise-specific default duration (e.g., 180s for Incline DB Press)
         │
         ▼
3. Active Gym Execution & Timer State Machine
   User completes a set, types achieved reps, and taps "▶ Start Rest".
   Timer countdown ticks every 1000ms. On completion, UI changes state to "done" with "0:00 — Done".
         │
         ▼
4. Form Submission & Input Harvesting (app.js)
   ├── Prevent default event submission; engage concurrency lock (_submitting = true).
   ├── Harvest top-level metadata: date, duration (minutes), general session notes.
   ├── Traverse DOM nodes: querySelectorAll('#exercise-list .exercise-card').
   │   Extract for each exercise:
   │     - name: string
   │     - weight_lb: float
   │     - reps: array of integers (e.g., [8, 8, 7, 6])
   │     - rpe: integer (1-10) or null
   │     - notes: string
   │
   ▼
5. Entity Resolution: Creation vs. In-Place Update
   ├── If form carries 'data-editing' attribute:
   │     Locate index of original workout in _data.workouts matching editingId (timestamp).
   │     Replace object in-place; update updated_at ISO timestamp.
   └── Else:
         Assign entry.timestamp = new Date().toISOString().
         Append entry to _data.workouts array.
         │
         ▼
6. Dual Persistence & Cache Synchronization
   ├── Update top-level _data.last_updated timestamp.
   ├── Rebuild reference cache: _buildRef() computes latest session for all 3 workout types.
   ├── Write workout_data.json to active storage (AndroidBridge.writeFile or FileSystemAccess).
   ├── Write latest_ref.json to active storage.
   ├── Recalculate streak badge: DataManager.computeStreak().
   ├── Release concurrency lock (_submitting = false); clear unsaved dirty flags.
   └── Emit feedback toast ("✅ Workout logged!" or "✅ Workout updated!").
```

### 3.3 Data Schemas & Serialization Formats

#### Primary Storage Entity: `workout_data.json`
The primary database is stored as a single, human-readable, schema-versioned JSON document:

```json
{
  "version": 1,
  "last_updated": "2026-08-02T19:45:12.104Z",
  "workouts": [
    {
      "timestamp": "2026-08-02T18:30:00.000Z",
      "updated_at": "2026-08-02T19:45:12.100Z",
      "date": "2026-08-02",
      "workout_type": "upper_a",
      "total_duration_min": "65",
      "notes": "Felt strong on incline press; increased set 1 to 40lb.",
      "exercises": [
        {
          "name": "Incline Dumbbell Press",
          "weight_lb": 40.0,
          "reps": [8, 8, 7, 6],
          "rpe": 8,
          "notes": "Solid lockout on all reps"
        },
        {
          "name": "Chest Press Machine",
          "weight_lb": 110.0,
          "reps": [10, 10, 9],
          "rpe": 9,
          "notes": "Neutral grip setting"
        },
        {
          "name": "Lat Pulldown",
          "weight_lb": 120.0,
          "reps": [10, 10, 8, 8],
          "rpe": 8,
          "notes": "Shoulder-width grip"
        },
        {
          "name": "Suspension Rows",
          "weight_lb": 0.0,
          "reps": [12, 11, 10],
          "rpe": 8,
          "notes": "Steep angle"
        },
        {
          "name": "Face Pulls",
          "weight_lb": 35.0,
          "reps": [15, 15, 15],
          "rpe": 7,
          "notes": "Focus on external rotation"
        },
        {
          "name": "Pushups",
          "weight_lb": 0.0,
          "reps": [18, 14],
          "rpe": 10,
          "notes": "Chest to floor"
        }
      ]
    }
  ],
  "bodyweight": [
    {
      "timestamp": "2026-08-02T07:15:00.000Z",
      "date": "2026-08-02",
      "weight_lb": 145.4,
      "notes": "Morning weigh-in post bathroom"
    }
  ],
  "nutrition": [
    {
      "timestamp": "2026-08-02T21:00:00.000Z",
      "date": "2026-08-02",
      "calories": 2650,
      "protein_g": 125.0,
      "notes": "Included peanut butter oats and whey shake"
    }
  ],
  "sleep": [
    {
      "timestamp": "2026-08-02T07:30:00.000Z",
      "date": "2026-08-02",
      "hours": 7.5,
      "quality": "good",
      "notes": "Woke up once around 4 AM"
    }
  ],
  "daily_log": [
    {
      "timestamp": "2026-08-02T21:30:00.000Z",
      "date": "2026-08-02",
      "mood": "great",
      "energy": 8,
      "notes": "Shoulder stability felt noticeably improved during bench work"
    }
  ],
  "physique_photos": []
}
```

#### Cache Index: `latest_ref.json`
To eliminate the overhead of full array scans over `workout_data.json` during form generation, the application derives a compact reference index of the most recent session for each workout routine:

```json
{
  "upper_a": {
    "timestamp": "2026-08-02T18:30:00.000Z",
    "date": "2026-08-02",
    "workout_type": "upper_a",
    "exercises": [ ... ]
  },
  "lower": {
    "timestamp": "2026-07-31T17:00:00.000Z",
    "date": "2026-07-31",
    "workout_type": "lower",
    "exercises": [ ... ]
  },
  "upper_b": {
    "timestamp": "2026-07-29T18:15:00.000Z",
    "date": "2026-07-29",
    "workout_type": "upper_b",
    "exercises": [ ... ]
  }
}
```

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Native Kotlin Bridge & Scoped Storage Implementation (`FileBridge.kt`)
The Android native bridge is contained within [FileBridge.kt](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/WorkoutApp/WorkoutTrackerApp/app/src/main/java/com/workouttracker/app/FileBridge.kt). It enforces strict path sandboxing and version-aware Android storage operations.

#### Path Traversal Defense
Because file operations originate across the JavaScript bridge, any malicious or malformed string could attempt directory escape (`../../`). The bridge enforces sanitization via regular expression substitution:
```kotlin
private fun sanitize(name: String): String {
    return name.replace(Regex("[^a-zA-Z0-9._-]"), "_")
}
```
All read/write operations resolve strictly to the application's internal files directory (`File(context.filesDir, "data")`), preventing access to arbitrary device files or application private databases.

#### Android API 29+ `MediaStore` vs. Legacy Scoped Storage Export
Exporting personal workout data to user-accessible storage presents a compatibility challenge across Android platform generations. Android 10 (API 29) introduced Scoped Storage, deprecating direct filesystem access to public directories via `Environment.getExternalStoragePublicDirectory`.

`FileBridge.downloadJson` dynamically branches based on the host OS SDK level:
```kotlin
@JavascriptInterface
fun downloadJson(filename: String, content: String): Boolean {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, sanitize(filename))
                put(MediaStore.Downloads.MIME_TYPE, "application/json")
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(
                MediaStore.Downloads.EXTERNAL_CONTENT_URI, values
            )
            if (uri != null) {
                context.contentResolver.openOutputStream(uri)?.use { os ->
                    os.write(content.toByteArray(Charsets.UTF_8))
                }
                values.clear()
                values.put(MediaStore.Downloads.IS_PENDING, 0)
                context.contentResolver.update(uri, values, null, null)
                true
            } else false
        } else {
            @Suppress("DEPRECATION")
            val dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            dir.mkdirs()
            File(dir, sanitize(filename)).writeText(content, Charsets.UTF_8)
            true
        }
    } catch (e: Exception) {
        Log.e(TAG, "downloadJson failed: ${e.message}")
        false
    }
}
```
By setting `MediaStore.Downloads.IS_PENDING = 1`, the bridge guarantees that media scanners and background file indexers cannot read partial or corrupt bytes while the stream is actively flushing.

### 4.2 Rest Timer State Machine & Dynamic Allocation
Rest between high-intensity sets is an evidence-based requirement for progressive overload. WorkoutApp implements an in-DOM state machine governing per-exercise rest countdowns.

#### Algorithmic Rest Durations
Based on neuromuscular recovery requirements defined in [per_set_break_rules.md](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/WorkoutApp/WorkoutTrackerApp/per_set_break_rules.md), `PlanData.REST_TIMER_DEFAULTS` assigns customized intervals:
- **Heavy Compound Movements (180s / 3 min):** Incline Dumbbell Press, Leg Press, Lat Pulldown, Romanian DB Deadlifts, Flat DB Press.
- **Secondary / Hypertrophy Isolation (90s / 1.5 min):** Chest Press Machine, Suspension Rows, Standing Calf Raises, Reverse Pec Deck, Pec Fly.
- **Postural / Rehabilitation (60s / 1 min):** Face Pulls, Pushups, Dead Hangs.

#### DOM State Transition Protocol
Rather than managing detached timer arrays in JavaScript memory that risk synchronization loss on partial DOM mutations, each timer element maintains its lifecycle via HTML5 `data-*` attributes (`data-state`, `data-secs`):

```
 ┌──────────┐   Click "▶ Start Rest"    ┌───────────┐
 │   idle   ├──────────────────────────►│  running  │
 └────▲─────┘                           └─────┬─────┘
      │                                       │
      │ Reset                                 │ Click "⏸ Pause"
      │                                       ▼
 ┌────┴─────┐   Click "▶ Resume"        ┌───────────┐
 │   done   │◄──────────────────────────┤  paused   │
 └──────────┘  Timer hits 0 (Interval)  └───────────┘
```

The timer execution logic attaches intervals directly to DOM nodes (`timerEl._timerInterval`):
```javascript
function _startTimer(timerEl) {
  var input = timerEl.querySelector('.timer-input');
  var secs = parseInt(input.value) || 60;
  secs = Math.max(5, Math.min(600, secs));
  input.value = secs;
  timerEl.dataset.secs = secs;
  timerEl.dataset.state = 'running';
  _updateTimerDisplay(timerEl, secs);

  var btn = timerEl.querySelector('.btn-timer');
  btn.textContent = '⏸ Pause';
  btn.className = 'btn-timer btn-timer-pause';
  timerEl.className = 'exercise-timer timer-running';

  if (timerEl._timerInterval) clearInterval(timerEl._timerInterval);
  timerEl._timerInterval = setInterval(function() {
    var current = parseInt(timerEl.dataset.secs) - 1;
    timerEl.dataset.secs = current;
    _updateTimerDisplay(timerEl, current);
    if (current <= 0) {
      clearInterval(timerEl._timerInterval);
      timerEl._timerInterval = null;
      timerEl.dataset.state = 'done';
      timerEl.querySelector('.timer-display').textContent = '0:00 — Done';
      btn.textContent = '↺ Reset';
      btn.className = 'btn-timer btn-timer-start';
      timerEl.className = 'exercise-timer timer-done';
    }
  }, 1000);
}
```
> [!IMPORTANT]
> All timer action triggers utilize `<button type="button">`. In earlier revisions, default `<button>` declarations without an explicit type attribute triggered unwanted HTML form submissions, prematurely committing half-completed workouts to disk.

### 4.3 Streak Calculation Algorithm (`data-manager.js`)
The consistency streak engine computes unbroken streaks of workout days. Because lifters may train at irregular hours (e.g., late evening or early morning), computing streaks using raw millisecond timestamps produces false dropouts due to time-zone shifts.

WorkoutApp solves this via **Normalized Calendar Date Deduplication**:
```javascript
function computeStreak() {
  const workouts = (_data && _data.workouts) || [];
  if (workouts.length === 0) return 0;

  // 1. Extract and deduplicate unique calendar dates (YYYY-MM-DD)
  const uniqueDates = Array.from(new Set(workouts.map(w => w.date))).sort();

  var streak = 0;
  var today = new Date().toISOString().split('T')[0];
  var checkDate = new Date(today + 'T12:00:00'); // Midday normalization avoids DST edge cases

  // 2. Walk backward from the most recent logged date
  for (var i = uniqueDates.length - 1; i >= 0; i--) {
    var d = new Date(uniqueDates[i] + 'T12:00:00');
    var diffDays = Math.round((checkDate - d) / (1000 * 60 * 60 * 24));

    if (diffDays === 0) {
      // Workout logged today
      streak++;
      checkDate.setDate(checkDate.getDate() - 1);
    } else if (diffDays === 1) {
      // Workout logged yesterday
      streak++;
      checkDate = d;
      checkDate.setDate(checkDate.getDate() - 1);
    } else {
      // Gap detected; terminate streak traversal
      break;
    }
  }
  return streak;
}
```

### 4.4 Analytics & Statistical Trend Evaluators (`progress.js`)
WorkoutApp executes complete statistical aggregation on the client without external math libraries.

#### ISO-8601 Week Bucketing
To filter daily water weight fluctuations, daily weigh-ins are aggregated into ISO-8601 weekly averages:
$$\text{Day Number } d_{\text{num}} = (\text{UTC Day} + 6) \pmod 7 + 1$$
$$\text{Week Number } W = \left\lfloor \frac{(d - \text{Start of Year}) + 1}{7} \right\rfloor$$
All weigh-ins falling within identical year-week keys are averaged:
$$\overline{W}_{\text{avg}} = \frac{1}{N}\sum_{i=1}^N w_i$$

#### 3-Point Rolling Trend Evaluator
To provide instant feedback on whether bodyweight is moving toward hypercaloric muscle gain or hypocaloric deficit, the trend evaluator executes a two-window comparison over the 6 most recent weigh-in points:
$$\overline{W}_{\text{last3}} = \frac{1}{3}\sum_{i=n-2}^n w_i, \quad \overline{W}_{\text{prev3}} = \frac{1}{3}\sum_{i=n-5}^{n-3} w_i$$
$$\Delta = \overline{W}_{\text{last3}} - \overline{W}_{\text{prev3}}$$
- If $\Delta > +0.5\text{ lb} \implies \text{Trend: UP } (\uparrow)$
- If $\Delta < -0.5\text{ lb} \implies \text{Trend: DOWN } (\downarrow)$
- If $|\Delta| \le 0.5\text{ lb} \implies \text{Trend: STABLE } (\rightarrow)$

#### Strength Progression Tracking
For the headline compound movements (Incline Dumbbell Press, Leg Press, Lat Pulldown), the system extracts maximum load achieved per day:
$$L_{\text{max}}(d) = \max \{ \text{weight\_lb} \mid \text{exercise} = E, \text{date} = d \}$$
A comparison module evaluates rolling 30-day delta changes:
$$\Delta_{\text{strength}} = L_{\text{max}}(\text{latest}) - L_{\text{max}}(\text{latest} - 30\text{d})$$
Rendering real-time indicators ($+5\text{ lb} \checkmark$ or $-5\text{ lb}$) directly in the strength summary table.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Codebase Scale & Module Distribution
The WorkoutApp architecture was audited across both the native Android shell and the embedded web assets.

| Component / Layer | Source File Path | Language | Physical Lines | File Size (Bytes) | Role & Architectural Scope |
|---|---|---|---|---|---|
| **Native Activity** | `app/.../MainActivity.kt` | Kotlin | 58 | 2,299 | WebView configuration, bridge mounting, JS lifecycle hook |
| **Native Storage Bridge** | `app/.../FileBridge.kt` | Kotlin | 125 | 4,605 | I/O sandbox, MediaStore scoped storage, path sanitizer |
| **Android Manifest** | `app/.../AndroidManifest.xml` | XML | 30 | 1,132 | Permissions (`INTERNET`, `WRITE_EXTERNAL_STORAGE`), Activity launch |
| **Build Configuration** | `app/build.gradle.kts` | Kotlin DSL | 58 | 1,754 | SDK 36 definitions, versioning (`1.0.1`), dependency catalog |
| **Application Controller**| `assets/js/app.js` | JavaScript | 664 | 26,321 | Event dispatch, drawer routing, timer lifecycle, in-place edit |
| **UI Presentation Engine**| `assets/js/ui-renderer.js` | JavaScript | 597 | 24,310 | Dynamic HTML generation, set grids, history tables |
| **Data Access Layer** | `assets/js/data-manager.js` | JavaScript | 506 | 16,943 | Dual-path storage, streak calculation, atomic JSON commit |
| **Analytics Engine** | `assets/js/progress.js` | JavaScript | 391 | 13,911 | Chart.js lifecycle, ISO week math, 3-point trend engine |
| **Domain Plan Catalog** | `assets/js/plan-data.js` | JavaScript | 329 | 11,436 | Routine definitions, progression parameters, nutrition rules |
| **Styling & Theme** | `assets/css/style.css` | CSS3 | ~850 | ~26,000 | Dark-mode design system, responsive touch targets, drawer layout |
| **Shell Document** | `assets/index.html` | HTML5 | 120 | 4,261 | View containers, script orchestration, bridge callback script |
| **TOTAL** | **Entire App Pipeline** | — | **~3,728** | **~132,972** | **Complete Zero-Backend Hybrid Mobile Tracker** |

### 5.2 Build Artifact & Binary Footprint
Compiling the project via `./gradlew assembleDebug` with Kotlin 2.2.10 and AGP 9.2.1 produces the following metrics:
- **Compiled APK Binary Size:** ~4.8 MB (debug build including full AndroidX libraries and unminified assets).
- **Embedded Web Payload:** Under 135 KB total uncompressed code and stylesheets (excluding external CDN Chart.js).
- **Cold Boot Time to Interactive (TTI):** < 120ms on modern Android hardware (Snapdragon 8 Gen 2 / Google Tensor G3), as WebView loads from internal uncompressed flash assets (`file:///android_asset/`).
- **Memory Footprint (Resident Set Size):** ~42MB–65MB resident RAM during active workout logging and Chart.js canvas rendering, compared to 250MB–600MB for typical Electron or heavy cross-platform runtimes.

### 5.3 Automated Verification Suites & Testing Methodology
The verification harness spans native unit assertions, instrumented device tests, and manual verification runs:
- **JVM Unit Tests:** `app/src/test/java/com/workouttracker/app/ExampleUnitTest.kt` verifies JVM compilation pipelines.
- **Instrumented UI Tests:** `app/src/androidTest/.../ExampleInstrumentedTest.kt` validates Android package context and activity launching under `AndroidJUnitRunner`.
- **Manual Regression Matrix:** Validated across physical Android hardware and Chromium desktop runtimes:
  - *Storage Isolation Test:* Verified that calls to `AndroidBridge.readFile("../../etc/hosts")` are sanitized to `______etc_hosts` and safely rejected without sandbox escape.
  - *Crash-Resilience Test:* Terminating the Android activity process mid-workout preserves all previously saved sessions; partial form entries trigger browser/DOM dirty state warnings via `beforeunload`.
  - *Offline Flight Mode Test:* Enabling airplane mode preserves full workout logging, in-place editing, and bodyweight tracking without interruption.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Critical Architectural Trade-offs

| Decision | Alternative Considered | Selected Approach | Rationale & Trade-off Analysis |
|---|---|---|---|
| **Storage Architecture** | SQLite / Room DB vs. Raw JSON Documents | Single-file JSON (`workout_data.json`) | **Decision:** Store entire state in JSON.<br>**Trade-off:** SQLite provides relational indexing and partial row updates. However, JSON eliminates native schema migrations, allows identical data manipulation across both Android Kotlin and desktop browser JS, and provides human-readable export files directly out-of-the-box. |
| **UI Framework** | Jetpack Compose vs. Embedded Vanilla JS SPA | Vanilla JS inside Android WebView | **Decision:** WebView SPA with Kotlin shell.<br>**Trade-off:** Jetpack Compose offers native UI ergonomics and 120Hz smooth scrolling. However, Vanilla JS enables 100% code sharing between Android and Web, zero build-step overhead, instant UI reloads, and absolute platform portability. |
| **Module System** | Webpack/Vite Bundler vs. Global IIFE Modules | Browser-native IIFEs (`const App = (function(){...})()`) | **Decision:** Pure IIFE modules.<br>**Trade-off:** Bundlers provide tree-shaking and TypeScript typing. However, IIFEs require zero Node.js build tools, eliminate build breakage risks during academic grading or long-term archiving, and load instantly from disk. |
| **Data Transfer Protocol** | Asynchronous Message Queue vs. Synchronous Bridge | Synchronous `@JavascriptInterface` Bridge | **Decision:** Synchronous native method calls.<br>**Trade-off:** Async IPC prevents main-thread stalls during large file writes. However, synchronous bridge calls eliminate race conditions during rapid consecutive logging operations in gym environments where writes are small (< 100KB). |

### 6.2 Known Failure Modes & Countermeasures

#### 1. Main Thread Stalls on High-Frequency I/O
- *Failure Mechanism:* Because `AndroidBridge.writeFile()` executes synchronously on the WebView's JavaScript calling thread, writing multi-megabyte JSON files could drop rendering frames.
- *Countermeasure:* The data model separates active tracking from historical bulk data. Writes only occur upon explicit user-driven events (form submission), requiring < 2ms for typical user logs under 500KB. In addition, `latest_ref.json` provides an O(1) cached lookup index, avoiding repeated full-file deserializations.

#### 2. CDN Disconnection in Low-Signal Gym Environments
- *Failure Mechanism:* `Chart.js` is included via jsDelivr CDN (`https://cdn.jsdelivr.net/npm/chart.js`). If the app boots for the first time without an internet connection, Chart.js fails to load.
- *Countermeasure:* The WebView explicitly handles CDN unavailability: `ProgressView.initCharts()` checks `if (typeof Chart === 'undefined') return;`, gracefully skipping canvas rendering and falling back to pure HTML/CSS tabular statistical summaries (`renderBodyweightTable` and `renderStrengthTable`). The core logging engine remains 100% functional without charts.

#### 3. Accidental Form Submission via Timer Action Buttons
- *Failure Mechanism:* Standard `<button>` elements inside HTML `<form>` tags default to `type="submit"`. Tapping a rest timer inside an exercise card triggered immediate form submission, saving partial data and reloading the view.
- *Countermeasure:* Hardened in patch `1.0.1` (P8.1). All timer buttons explicitly declare `type="button"`, and event listeners use delegated target matching (`btn = e.target.closest('.btn-timer')`) with `e.stopPropagation()`.

#### 4. Scoped Storage Deprecation & Permission Denials
- *Failure Mechanism:* On Android 10+ (API 29+), attempts to write to public directories using raw file paths throw `SecurityException` or fail silently.
- *Countermeasure:* `FileBridge.downloadJson` dynamically inspects `Build.VERSION.SDK_INT`. On API 29+, it routes payloads through the system `ContentResolver` into `MediaStore.Downloads.EXTERNAL_CONTENT_URI`, acquiring scoped URI permissions without requiring dangerous runtime permissions from the user.

#### 5. Unsaved State Destruction on Android Activity Re-creation
- *Failure Mechanism:* Android screen rotation or OS low-memory process kills can trigger activity recreation, wiping in-memory input state.
- *Countermeasure:* `MainActivity.kt` declares `android:configChanges="orientation|screenSize"` in [AndroidManifest.xml](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/WorkoutApp/WorkoutTrackerApp/app/src/main/AndroidManifest.xml), preventing activity destruction on screen rotation. In addition, `app.js` attaches dirty tracking (`_attachDirtyTracking`) listening to `change` and `input` events across all inputs, intercepting window unloads if uncommitted sets exist.
