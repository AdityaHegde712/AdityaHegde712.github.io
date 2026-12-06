# Portfolio_v2: Zero-Runtime-Overhead Machine Learning & Systems Engineering Portfolio Platform

## 1. Executive Summary & Problem Framing

### 1.1 The Production Engineering Challenge
Traditional personal portfolios in software and machine learning engineering frequently suffer from an acute dichotomy: they are either built using bloated frontend frameworks (e.g., massive Next.js/Gatsby configurations bundling hundreds of megabytes of `node_modules`, hydration delays, fragile dynamic hosting, and vendor lock-in) or they degenerate into static, uninformative text resumes hosted on basic pages. For an ML infrastructure and systems engineer, a portfolio is not merely a promotional facade; it serves as a live, functional testament to the author’s engineering philosophy—demonstrating runtime efficiency, deterministic behavior, robust failure isolation, zero-bloat asset delivery, and distributed system integration.

`Portfolio_v2` addresses this challenge by establishing an ultra-lightweight, zero-build, CDN-resilient portfolio platform coupled with an asynchronous, containerized generative AI backend and an in-browser dynamic artifact runtime. It showcases the candidate's engineering work across high-throughput computer vision pipelines, distributed model training, edge AI, and geospatial intelligence.

### 1.2 System Hypothesis & Objectives
The core architectural thesis of `Portfolio_v2` is that high performance, rich interactivity, accessibility, and modern reactive rendering can be achieved without heavy local node toolchains, static site generator compilation bottlenecks, or expensive monolithic backend servers.

The system's principal objectives encompass:
1. **Sub-Second Global First Contentful Paint (FCP):** Constructing the primary interface with semantic HTML5, modern CSS3 custom properties (design tokens), and vanilla ES6+ JavaScript, bypassing framework hydration entirely on the critical path.
2. **Context-Aware Interactive AI Assistant:** Deploying an event-driven AI chat interface backed by a containerized FastAPI microservice running Google's `gemini-2.5-flash` model on Hugging Face Spaces, fortified with strict recruiter-centric system prompts and instant client-side heuristic failover.
3. **Decoupled Dynamic Artifact Execution (`learn/sys/`):** Embedding an in-browser JSX transpilation and execution engine via React 18 UMD and standalone Babel, dynamically loading complex stateful interactive tools (such as the 7-phase MLE System Design Roadmap) without polluting the root DOM or degrading root page load speed.
4. **Targeted Multi-Track Asset Delivery:** Implementing a rate-limited, modal-driven document distribution subsystem that delivers domain-specialized resumes (Software Engineering/Systems, AI/ML Infrastructure, Academic/Research, and Master) with strict click throttling to prevent abuse.
5. **Production Telemetry & Observability:** Integrating Google Analytics 4 (GA4) with strict HTTP-level security metadata (`X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`) and performant DOM intersection tracking.

### 1.3 Target Audience & Operational Environments
- **Primary Audience:** Technical recruiters, engineering hiring managers, senior systems architects, and research collaborators evaluating proficiency in ML infrastructure, GPU inference pipelines, computer vision, and backend systems.
- **Client Execution Environments:** Modern evergreen web browsers (Chromium >= 100, Firefox >= 95, WebKit/Safari >= 15) across desktop, tablet, and mobile form factors.
- **Backend Execution Environment:** Dockerized Linux container on Hugging Face Spaces hosting FastAPI and Uvicorn on port 7860, utilizing the Google Generative AI SDK over secure outbound HTTPS.

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Topology
`Portfolio_v2` is designed according to a Decoupled Hybrid Architecture:

```
+-----------------------------------------------------------------------------------------+
|                                     CLIENT LAYER                                        |
|                                                                                         |
|  +-----------------------------------------------------------------------------------+  |
|  |                            Root SPA (index.html)                                  |  |
|  |  Semantic HTML5 | CSS3 Design Tokens | IntersectionObserver | Responsive Layout   |  |
|  +-----------------------------------------------------------------------------------+  |
|         |                                      |                               |        |
|         v                                      v                               v        |
|  +---------------+                    +------------------+           +---------------+  |
|  | script.js     |                    | Resume Modal Sub |           | Static PDF    |  |
|  | - ScrollReveal|                    | - Rate Limiting  |           | Delivery      |  |
|  | - Nav Tracker |                    | - Role Selector  |           | SWE / AIML /  |  |
|  | - Chat Client |                    +------------------+           | Research      |  |
|  +---------------+                                                   +---------------+  |
|         |                                                                               |
|         | (Async POST JSON)                                                             |
|         v                                                                               |
|  +-----------------------------------------------------------------------------------+  |
|  |                       Subsystem: In-Browser Artifact Engine                       |  |
|  |                        (/learn/sys/index.html - Sandbox)                          |  |
|  |  React 18 (UMD) + Babel Standalone Transpiler + System Design MLE Roadmap (.jsx)  |  |
|  +-----------------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------------+
                                          |
                                          | HTTPS / TLS 1.3
                                          v
+-----------------------------------------------------------------------------------------+
|                                  REMOTE BACKEND LAYER                                   |
|                        (Hugging Face Space: Docker Container)                           |
|                                                                                         |
|  +-----------------------------------------------------------------------------------+  |
|  |                        FastAPI / Uvicorn (Port 7860)                              |  |
|  |  CORS Middleware (allow_origins=["*"]) | Strict Guardrail Concatenation          |  |
|  +-----------------------------------------------------------------------------------+  |
|                                         |                                               |
|                                         | gRPC / REST (google-generativeai SDK)         |
|                                         v                                               |
|  +-----------------------------------------------------------------------------------+  |
|  |                  Google Gemini API ('gemini-2.5-flash') Engine                    |  |
|  |  Deterministic System Prompt Injection | Recruiter Brain | Ground Truth Data      |  |
|  +-----------------------------------------------------------------------------------+  |
+-----------------------------------------------------------------------------------------+
```

### 2.2 Technology Stack Breakdown

| Layer | Technology | Version / Specification | Rationale & Operational Role |
| :--- | :--- | :--- | :--- |
| **Markup & Semantics** | HTML5 | Living Standard | Native semantic tags (`<header>`, `<main>`, `<section>`, `<article>`, `<nav>`, `<footer>`) ensuring screen reader compatibility and top-tier SEO/Lighthouse scoring. |
| **Style & Design System** | CSS3 | Custom Properties Level 1 | 1,932 lines of bespoke CSS variables, glassmorphic blur filters (`backdrop-filter: blur(12px)`), dark-mode palette (`#07070d`), dot-grid canvas simulation, and GPU-accelerated transitions. |
| **Client Scripting** | Vanilla JavaScript | ECMAScript 2022+ | Zero external bundle dependencies. Direct DOM manipulation, native `IntersectionObserver`, `requestAnimationFrame` debouncing, and `fetch` streaming APIs. |
| **Artifact Transpiler** | Babel Standalone | 7.x (CDN) | Client-side Just-In-Time (JIT) compilation of React JSX syntax in `learn/sys/index.html`, eliminating the need for Webpack, Rollup, or Vite builds for roadmap viewing. |
| **Artifact UI Runtime** | React & ReactDOM | 18.2.0 (UMD Production) | Declarative state management (`useState`) for multi-phase interactive navigation, phase state transitions, and responsive tab indexing. |
| **Backend Microservice** | FastAPI | 0.100+ / Python 3.10-slim | Ultra-lightweight asynchronous ASGI web framework hosting REST endpoints (`/chat`, `/test`, `/`) with automatic Pydantic request validation. |
| **ASGI Server** | Uvicorn | 0.23+ | High-throughput asynchronous event loop server bound to `0.0.0.0:7860`. |
| **LLM Inference SDK** | `google-generativeai` | 0.3.0+ | Google GenAI SDK interfacing with `gemini-2.5-flash` model for sub-second, instruction-following chat responses. |
| **Containerization** | Docker | Linux Debian slim | Reproducible deployment artifact packaging Python runtime, pinned dependencies, and server commands. |
| **Typography** | Google Fonts | Inter (300–700), JetBrains Mono (400–700) | Dual-font typography hierarchy: Inter for UI prose; JetBrains Mono for metrics, code snippets, and system design telemetry. |
| **Observability** | Google Analytics 4 | GA4 (`G-G0SHZX9DQ3`) | Event tracking for visitor engagement, section visibility, and resume conversions. |

### 2.3 Concrete Communication Protocols
- **Client-to-Backend Chat Protocol:** HTTP/1.1 or HTTP/2 over TLS 1.3 via `POST https://adityahegde712-my-ai.hf.space/chat`. Request payload: `application/json` containing `{"message": "<text> + <guardrails>"}`. Response payload: `{"response": "<text>"}`.
- **Diagnostic API Protocol:** `GET /test` for health checks and prompt validation; `GET /` for server heartbeats and route introspection.
- **CORS Negotiation:** `CORSMiddleware` configured with wildcard origin authorization (`*`) for cross-site requests between GitHub Pages (`https://adityahegde712.github.io`) and Hugging Face infrastructure.
- **Client Artifact Ingestion Protocol:** Asynchronous `GET` fetch requests targeting local JSX flat files (`../../artifacts/system-design-mle-roadmap.jsx`) followed by runtime string sanitization and in-memory evaluation.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Critical Rendering Path & DOM Initialization
The startup sequence of the portfolio operates with minimal CPU cycles and zero runtime framework tax:

```
[Browser Request]
       |
       v
1. HTML Parse & Font Preconnect (fonts.googleapis.com, fonts.gstatic.com)
       |
       v
2. CSS OM Construction (styles.css: 1,932 lines of variables & layouts)
       |
       v
3. DOM Tree Completion -> DOMContentLoaded Triggered
       |
       +---> initScrollReveal()      : Registers IntersectionObserver on '.reveal' nodes
       +---> initNavigation()        : Attaches mobile drawer toggle, overlay, & ESC keybinds
       +---> initNavScrollEffect()   : Binds rAF-debounced scroll listener for border/glass styling
       +---> initActiveNavTracking() : IntersectionObserver tracks active sections into nav links
       +---> initResumeModal()       : Configures modal overlay, escape listeners, & rate limiting
       +---> initChat()              : Sets up FAB triggers, expand/collapse toggles, chat event loop
```

### 3.2 Asynchronous Generative AI Chat Pipeline
The interactive chat widget (`initChat`) implements an end-to-end resilient request loop that protects against external network outages, rate limits, and model hallucinations:

```
[User Input Event (Enter / Click #chat-send)]
       |
       +---> Read & sanitize input value (trim whitespace)
       +---> Instantly append user message bubble to #chat-messages DOM
       +---> Instantiate and append animated 3-dot typing indicator (.chat-typing)
       +---> Auto-scroll #chat-messages container (scrollTop = scrollHeight)
       |
       v
[Payload Assembly]
       |
       +---> Append system guardrail:
       |     "\n\n(IMPORTANT: Answer in 1-2 concise, conversational paragraphs.
       |      Do NOT use markdown points, bolding, or lists. NO ASTERISKS. Respond in plain text only.)"
       +---> Construct JSON: {"message": user_input + guardrail}
       |
       v
[Network Dispatch: fetch(HF_SPACE_URL + '/chat')]
       |
       +=========================================+
       |   Remote Server (FastAPI on HF Space)   |
       |                                         |
       | 1. Intercept POST /chat                 |
       | 2. Pydantic validate ChatRequest        |
       | 3. Prepend SYSTEM_PROMPT (Recruiter AI) |
       | 4. Call gemini-2.5-flash inference      |
       | 5. Return JSON {"response": text}       |
       +=========================================+
       |
       +---> [HTTP 200 OK Response Received]
       |            |
       |            v
       |     Remove .chat-typing node
       |     Create .chat-message--ai DOM node
       |     Insert response text via createTextNode (XSS-safe)
       |     Scroll container to bottom
       |
       +---> [Network / HTTP Failure Catch Block]
                    |
                    v
             Log error to console
             Remove .chat-typing node
             Execute getMockResponse(userInput) (Client-side heuristic engine)
             Render fallback answer as .chat-message--ai node
```

### 3.3 Dynamic In-Browser Artifact Compilation Engine (`learn/sys/`)
To deliver rich, interactive pedagogical tools without maintaining an independent Node/Vite build pipeline, the application contains a standalone artifact execution harness in `learn/sys/index.html`.

```
[Browser Loads learn/sys/index.html]
       |
       v
1. Mount Skeleton Loader (.loader-spinner + .loader-text)
2. Execute async function loadArtifact()
       |
       v
3. fetch('../../artifacts/system-design-mle-roadmap.jsx')
       |
       v
4. String Transformation & AST Sanitization:
   - Regex replace: import { useState } from "react"; -> const { useState } = React;
   - Regex strip: import ... from ...; -> ''
   - Regex replace: export default function App -> function ArtifactApp
       |
       v
5. In-Browser Babel Transpilation:
   const transformed = Babel.transform(code, { presets: ['react'] }).code;
       |
       v
6. Execution String Assembly & Dynamic Evaluation:
   const componentDefinition = transformed + '\n;ArtifactApp;';
   const ArtifactComponent = eval(componentDefinition);
       |
       v
7. React 18 Root Mounting:
   const root = ReactDOM.createRoot(document.getElementById('root'));
   root.render(React.createElement(ArtifactComponent));
       |
       +---> [On Error]: Catch block replaces DOM with red JetBrains Mono error card
```

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Design System & CSS Token Architecture
The visual presentation is powered by an uncompromising design system codified in [styles.css](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/styles.css). It is engineered around an ultra-dark background palette (`#07070d`) layered with dot-grid SVG background masking and CSS custom properties:

```css
:root {
  --bg-primary: #07070d;
  --bg-secondary: #0c0c15;
  --bg-card: #101018;
  --bg-card-hover: #15151f;
  --bg-nav: rgba(7, 7, 13, 0.82);

  --text-primary: #e2e2ed;
  --text-secondary: #8282a0;
  --text-muted: #505068;

  --accent: #00d4aa;              /* High-visibility Teal */
  --accent-hover: #00eabc;
  --accent-dim: rgba(0, 212, 170, 0.08);
  --accent-glow: rgba(0, 212, 170, 0.18);
  --accent-secondary: #6366f1;    /* Deep Indigo */
  --accent-secondary-dim: rgba(99, 102, 241, 0.08);

  --border: rgba(255, 255, 255, 0.06);
  --border-hover: rgba(255, 255, 255, 0.12);
  --gradient-text: linear-gradient(135deg, var(--accent), var(--accent-secondary));
  --transition: 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
```

#### Visual Polish & Micro-Interactions:
- **Dot-Grid Simulation:** A persistent background dot grid rendered via CSS radial gradients, lending a CAD/infrastructure aesthetic without loading external raster textures.
- **Glassmorphism:** Navigation and modals leverage `backdrop-filter: blur(12px)` and subtle alpha borders (`rgba(255, 255, 255, 0.06)`), maintaining legibility over underlying content.
- **Hardware-Accelerated Scroll Reveal:** Elements decorated with `.reveal` are initialized with `opacity: 0; transform: translateY(24px);`. Upon intersection, classes such as `.reveal--visible` trigger GPU-accelerated cubic-bezier transitions (`transform 0.6s cubic-bezier(0.16, 1, 0.3, 1)`).

### 4.2 High-Performance DOM Observers & Scroll Throttling
In [script.js](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/script.js), all layout tracking avoids expensive synchronous layout recalculations (reflows):

1. **RequestAnimationFrame-Debounced Scroll State:**
```javascript
function initNavScrollEffect() {
  const nav = document.getElementById("main-nav");
  if (!nav) return;
  let ticking = false;

  function updateNav() {
    if (window.scrollY > 50) {
      nav.style.borderBottomColor = "rgba(255, 255, 255, 0.08)";
      nav.style.background = "rgba(7, 7, 13, 0.95)";
    } else {
      nav.style.borderBottomColor = "";
      nav.style.background = "";
    }
    ticking = false;
  }

  window.addEventListener("scroll", () => {
    if (!ticking) {
      window.requestAnimationFrame(updateNav);
      ticking = true;
    }
  }, { passive: true });
}
```
*Engineering Nuance:* `{ passive: true }` instructs the browser’s compositor thread that the event handler will never call `e.preventDefault()`, eliminating scrolling stutter.

2. **Dual IntersectionObserver Infrastructure:**
   - **Scroll Reveal Observer:** Configured with `threshold: 0.1` and `rootMargin: "0px 0px -40px 0px"`. Immediately calls `observer.unobserve(entry.target)` upon entry, freeing memory and eliminating ongoing intersection computations.
   - **Active Navigation Tracker:** Uses `threshold: 0.15` and asymmetric root margins (`rootMargin: "-72px 0px -50% 0px"`), precisely mapping the viewport focus area to the corresponding header link without false positives.

### 4.3 Rate-Limited Multi-Track Resume Distribution Subsystem
To ensure prospective employers review documentation pertinent to specific engineering disciplines, the resume delivery engine is split across specialized PDF assets:
1. `aditya_hegde_swe_resume.pdf` — Backend, distributed systems, platform infrastructure.
2. `aditya_hegde_aiml_resume.pdf` — Computer vision, GPU inference optimization, PyTorch workflows.
3. `aditya_hegde_research_resume.pdf` — Space risk management, medical imaging, distributed AI papers.
4. `aditya_hegde_master_resume.pdf` — Comprehensive engineering history.

To mitigate clickjacking, rapid automated scraping, and double-download race conditions, [script.js](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/script.js#L150-L198) enforces an explicit software rate limiter:
```javascript
let lastRequestTime = 0;
const RATE_LIMIT_MS = 1000;

resumeOptions.forEach((option) => {
  option.addEventListener("click", (e) => {
    const now = Date.now();
    if (now - lastRequestTime < RATE_LIMIT_MS) {
      e.preventDefault();
      return;
    }
    lastRequestTime = now;
    setTimeout(closeModal, 100);
  });
});
```

### 4.4 Resilient Conversational AI Backend & Local Heuristics
The backend microservice in [screenshots/huggingface/app.py](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/screenshots/huggingface/app.py) runs on Python 3.10 and FastAPI. It encapsulates a strict system prompt that constrains `gemini-2.5-flash` to verified facts, preventing hallucinated credentials:

```python
SYSTEM_PROMPT = """
You are Aditya Hegde's Portfolio Assistant.
Your primary audience is technical recruiters and hiring managers evaluating him for ML Engineer, Applied AI, Computer Vision, or AI Infrastructure roles.
Answer questions using only the verified information below.
Be concise, metrics-driven, and professional.
Do not fabricate experiences, metrics, or technologies.
...
"""
```

#### Dual-Tier Failover Architecture:
If the Hugging Face Space sleeps (cold-start spin up on free-tier containers), hits Google GenAI quota boundaries, or encounters network isolation, the frontend invokes `getMockResponse(userInput)`. This client-side heuristic engine performs keyword classification across eight intent categories:
- **Projects Intent:** Matches `["project", "built", "build"]` -> Synthesizes SUHORA geospatial pipeline, Marine Debris Detector, Seg2Box, and Denoising Autoencoder.
- **Experience Intent:** Matches `["experience", "work", "intern", "job"]` -> Summarizes SUHORA and Woxsen University roles.
- **Skills Intent:** Matches `["skill", "tech", "stack", "language", "tool"]` -> Lists PyTorch, Docker, FastAPI, AWS, CUDA concepts.
- **Education Intent:** Matches `["education", "school", "university", "degree", "gpa"]` -> Cites SJSU MS AI (4.0 GPA) and Woxsen B.Tech (3.73 GPA, 8x Dean's List).
- **Publications Intent:** Matches `["paper", "publication", "research"]` -> Returns IEEE ICEPES 2024 and Springer ICETSS 2024 citations.
- **Leadership Intent:** Matches `["leader", "club", "officer"]` -> Summarizes Chief Projects Officer role (17 projects, 70+ contributors).
- **Contact / Conversational Intent:** Matches `["contact", "email", "hire"]` or greetings -> Returns direct reach-out options.

### 4.5 The Interactive MLE System Design Roadmap Subsystem
Located in [artifacts/system-design-mle-roadmap.jsx](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/artifacts/system-design-mle-roadmap.jsx), this 504-line React component serves as an interactive curriculum for Machine Learning Systems Engineering. Structured into 7 sequential phases over 9–11 weeks, it systematically links distributed systems concepts with ML infrastructure challenges:

```
+-----------------------------------------------------------------------------------------------+
|                        SYSTEM DESIGN FOR ML ENGINEERS CURRICULUM                              |
+-----------------------------------------------------------------------------------------------+
| Phase 01: How Systems Think: Fundamentals (1–1.5 wks)                                         |
|           Scalability Primitives | CAP Theorem | Consistency Models | P99 Latency & SLOs       |
+-----------------------------------------------------------------------------------------------+
| Phase 02: Databases: Picking the Right Store (1.5–2 wks)                                       |
|           SQL Indexing & Pooling | Redis Eviction | Vector DBs (HNSW/IVF-Flat) | Dual-Write Sync  |
+-----------------------------------------------------------------------------------------------+
| Phase 03: APIs, Services & Async Communication (1–1.5 wks)                                    |
|           REST Semantics | gRPC & Protobufs | Celery Queues | Circuit Breakers & Jitter Retries   |
+-----------------------------------------------------------------------------------------------+
| Phase 04: Infrastructure: Containers, Orchestration & CI/CD (1.5–2 wks)                       |
|           Multi-stage Docker | K8s HPA on GPU Utilization | Canary Deployments | DVC Lineage   |
+-----------------------------------------------------------------------------------------------+
| Phase 05: ML System Design Patterns (1.5 wks)                                                 |
|           Synchronous vs Async Batch | Triton / TorchServe | Dynamic Batching | Feature Stores |
+-----------------------------------------------------------------------------------------------+
| Phase 06: System Design Interview Playbook (1 wk)                                             |
|           Requirements Clarification | Capacity Back-of-Envelope | Fault Scenarios Breakdown  |
+-----------------------------------------------------------------------------------------------+
| Phase 07: Guided Capstone Project (2–3 wks)                                                   |
|           Production CV Inference Platform: FastAPI + Postgres + Redis + Celery + MinIO +     |
|           FAISS Similarity + Prometheus/Grafana Telemetry + LangGraph Agent Layer             |
+-----------------------------------------------------------------------------------------------+
```

The component exposes dynamic state management: selecting any phase updates the view with detailed conceptual goals, specialized "ML Angles" (highlighting distributed systems failure modes in ML pipelines), exhaustive topic trees, and direct links to foundational literature (e.g., Kleppmann’s *Designing Data-Intensive Applications*, Andy Pavlo's CMU 15-445, Chip Huyen's *ML Systems Design*).

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 System Performance & Asset Footprint
The architecture of `Portfolio_v2` enforces lean file budgets and rapid runtime processing:

| Asset / Component | Source Path | Raw Size | Disk Footprint | Load Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Main HTML Document** | `index.html` | 59.9 KB | 1,237 lines | Immediate HTTP delivery; non-blocking defer scripts |
| **Bespoke Style Sheet** | `styles.css` | 37.1 KB | 1,932 lines | Single render-blocking CSS payload; zero external dependencies |
| **Client Script Engine** | `script.js` | 12.5 KB | 379 lines | Native ES6+ module script |
| **System Design JSX** | `artifacts/...roadmap.jsx`| 30.7 KB | 504 lines | Asynchronously fetched only when navigating to `/learn/sys/` |
| **Artifact Loader Harness**| `learn/sys/index.html` | 5.1 KB | 136 lines | Lightweight dynamic sandbox |
| **FastAPI Backend Server**| `huggingface/app.py` | 3.6 KB | 95 lines | Containerized microservice |
| **Headshot Photography** | `static/profile.jpg` | ~45 KB | Compressed JPEG | High-priority eager load with explicit aspect sizing (260x260) |
| **Curated Resumes (4x)** | `static/*.pdf` | ~400 KB total | Vector PDFs | Modal on-demand delivery with click rate limiting |

### 5.2 Quantifiable Engineering Achievements Showcased
The portfolio rigorously documents the author's verified empirical metrics across industry engineering and academic research:

#### 1. Geospatial ML Inference Pipeline (SUHORA Technologies)
- **Pixel Throughput:** Ingested, preprocessed, and executed inference on **over 15 billion pixels** (~150 massive satellite tiles).
- **Latency Optimization:** Slashed end-to-end inference turnaround time from **~7 minutes down to <1 minute** (>85% reduction) per 10,000 km² batch via hybrid C#/Python tiling, memory-guarded GPU workers, and in-memory reconstruction.
- **Detection Precision:** Delivered a **+40% mAP improvement** through systematic model iteration and overlap-aware polygon boundary reconciliation.
- **Production Scale:** Processed **900+ high-resolution satellite scenes** with an evaluation accuracy exceeding **95%**.

#### 2. Denoising Autoencoder & Compression Pipeline
- **Quality Metrics:** Achieved **> 35 dB Peak Signal-to-Noise Ratio (PSNR)** and **> 0.95 Structural Similarity Index (SSIM)** on benchmark image sets.
- **Runtime Inference Latency:** Optimized to **< 30 ms** on 512×512 inputs through post-training pruning, FP16/INT8 quantization, and hardware-specific kernel compilation.
- **Team Leadership:** Orchestrated a **12-engineer team** using trunk-based development and automated GitHub Actions CI/CD validation.

#### 3. Seg2Box Annotation Conversion Tool
- **Computational Efficiency:** Reached **< 1 ms per JSON** conversion throughput.
- **Matching Quality:** Achieved a **+13% precision improvement** by discarding classic Intersection over Union (IoU) in favor of Minimum Area Intersection (IoMin) matching for nested and occluded segmentation contours.
- **Pipeline Overhead:** Reduced upstream dataset preprocessing bottlenecks by **40%**.

#### 4. Marine Debris Detection System
- **Dataset Scale:** Validated on **1,000+ multi-spectral images** from Sentinel-2 and PlanetScope constellations.
- **Accuracy & Robustness:** Maintained **> 90% validation accuracy** with a **+15% precision increase** over baseline models by fusing PyTorch CNN detectors with algorithmic spectral fallbacks (NDWI, NDVI, FDI).

#### 5. Distributed Systems & Video Interpolation Research (Woxsen University)
- **Interpolation Speed:** Increased optical flow video frame interpolation throughput by **28.5%** while simultaneously lifting PSNR and SSIM scores.
- **Federated Convergence:** Accelerated federated learning convergence across **10+ edge devices by 15%**.
- **Network Efficiency:** Cut distributed model parameter synchronization communication overhead by **50%**.

### 5.3 Technical Leadership Benchmarks (SJSU AI & ML Club)
- **Active Project Portfolio:** Directly oversaw **17 active machine learning and systems engineering projects** spanning edge inference, generative modeling, and autonomous perception.
- **Engineering Leadership:** Mentored and managed **8 Project Officers** across technical reviews, GitHub branch management, and milestone verification.
- **Contributor Base:** Managed **70+ active student contributors** across computer science and engineering disciplines.
- **Industry Engagements:** Directed **5 formal industry collaboration initiatives**, aligning student engineering deliverables with production sponsor specifications.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Architectural Trade-offs & Decision Matrix

| Architectural Choice | Alternative Considered | Selected Rationale | Engineering Trade-off |
| :--- | :--- | :--- | :--- |
| **Vanilla HTML5/CSS3/ES6+ SPA** | Next.js / React 19 SPA | Delivers zero-latency First Contentful Paint (<200ms), eliminates build tooling rot, avoids hydration mismatch bugs, and requires zero Node runtime servers. | Foregoes automated server-side bundling, TypeScript compile-time JSX checks on the root page, and npm component ecosystem integration. |
| **In-Browser JSX Dynamic Transpilation (`/learn/sys`)** | Pre-compiled Vite Build Subdomain | Allows the MLE roadmap JSX artifact to be maintained directly as a human-readable, raw source file without triggering complex cross-repository multi-page builds. | Requires client browser to download Babel Standalone (~2MB CDN) and React UMD on the `/learn/sys` route, adding an initial ~800ms compilation step on that isolated page. |
| **Hugging Face Spaces + FastAPI AI Backend** | Cloudflare Workers / AWS Lambda | Provides a free, continuous Python runtime capable of utilizing the official Google GenAI Python SDK and flexible containerization without cold-start memory constraints. | Free container tiers sleep after periods of inactivity, introducing potential 10–30s spin-up delays on first requests (necessitating the client fallback engine). |
| **Heuristic Client-Side Fallback Engine** | Generic "Backend Offline" Error Message | Guarantees that recruiters always receive accurate, structured answers regarding experience, projects, GPA, and skills even during network or backend failures. | Pattern matching relies on keyword presence (`includes()`) rather than full semantic embeddings, limiting response flexibility for highly nuanced user queries. |
| **Software Rate Limiting on Resume Downloads** | Cloudflare WAF / Server Token Exchange | Eliminates server-side state tracking and session databases while protecting client bandwidth and preventing multiple conflicting tab launches. | Operates purely within the client session; an advanced user can bypass rate limiting by executing commands in DevTools or directly issuing curl requests. |

### 6.2 Failure Modes, Hazard Analysis & Defensive Countermeasures

#### 1. Remote Generative Backend Outage or Cold-Start Sleep
- **Failure Trigger:** A user opens the chat widget while the Hugging Face Space is spinning down, experiences a 504 Gateway Timeout, or triggers a 429 Too Many Requests response from the Gemini API.
- **Defensive Countermeasure:** In [script.js](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/script.js#L255-L262), the API call is wrapped in a robust `try...catch` block. Upon any exception, the UI cleanly removes the `.chat-typing` DOM node and immediately calls `getMockResponse(text)`. The user receives a contextual, metrics-accurate answer without observing broken layouts or unhandled promise rejections.

#### 2. Cross-Site Scripting (XSS) via Generative Content Injection
- **Failure Trigger:** An adversarial prompt injection attempts to coax the LLM or fallback into emitting malicious HTML/JavaScript tags (`<script>alert(1)</script>`).
- **Defensive Countermeasure:** In `addMessage()`, user and AI message bodies are rendered using `document.createTextNode(text)` rather than `innerHTML`:
```javascript
function addMessage(text, type) {
  const msg = document.createElement("div");
  msg.className = "chat-message chat-message--" + type;
  ...
  const content = document.createTextNode(text);
  msg.appendChild(content);
  messagesEl.appendChild(msg);
}
```
This guarantees that all rendered text is treated strictly as string data by the browser engine, preventing DOM injection attacks.

#### 3. Client-Side Artifact Transpilation Syntax Failure
- **Failure Trigger:** A syntax error or malformed JSX tag inside `system-design-mle-roadmap.jsx` breaks Babel transpilation during in-browser compilation.
- **Defensive Countermeasure:** In [learn/sys/index.html](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/Portfolio_v2/learn/sys/index.html#L118-L129), the execution string evaluation is wrapped in a structured `try...catch` envelope. If compilation fails, the DOM spinner is replaced with a styled red diagnostic card showing the exact error message in JetBrains Mono font, preserving layout stability.

#### 4. Navigation & Viewport Scroll Desynchronization
- **Failure Trigger:** High-frequency mouse-wheel scrolling or rapid keyboard navigation triggers layout thrashing, causing the active navigation state to desynchronize from the user's viewport location.
- **Defensive Countermeasure:** The active navigation system leverages `IntersectionObserver` with an asymmetric top margin (`rootMargin: "-72px 0px -50% 0px"`). This decouples position calculation from scroll events, ensuring that navigation indicators update deterministically only when a section occupies the viewport's primary reading threshold.

---

## 7. Comprehensive Codebase Map & File Signatures

```
Portfolio_v2/
├── index.html                               # Root Single-Page Application (1,237 lines, 59.9 KB)
├── styles.css                               # Bespoke CSS3 Design Tokens & Glassmorphic System (1,932 lines, 37.1 KB)
├── script.js                                # Core Client Interactivity, Observers, & Fallback Engine (379 lines, 12.5 KB)
├── README.md                                # Repository Documentation & Metric Summary (189 lines, 4.8 KB)
├── info.txt                                 # Master Brief, Experience Records, & Credential Inventory (297 lines, 6.9 KB)
├── answers.txt                              # Configuration Answers for Assets, Links, & UI Preferences (14 lines, 766 B)
├── artifacts/
│   └── system-design-mle-roadmap.jsx        # 7-Phase Interactive MLE System Design Curriculum (504 lines, 30.7 KB)
├── learn/
│   └── sys/
│       └── index.html                       # In-Browser Babel/React 18 Transpiler Sandbox (136 lines, 5.1 KB)
├── screenshots/                             # UI Progression & Architecture Captures
│   ├── Academic.png                         # Education Section Rendering
│   ├── Hero.png                             # Above-the-fold Viewport Capture
│   ├── Work_experience.png                  # SUHORA & Woxsen Timeline Cards
│   ├── contact_and_footer.png               # Contact Section & Social Anchors
│   ├── deep_dive.png                        # Architectural Deep-Dive Grid
│   ├── leadership.png                       # SJSU AI & ML Club Metrics Display
│   ├── projects1.png / projects2.png / ...  # Project Case Study Cards
│   ├── research.png                         # IEEE & Springer Publication Cards
│   ├── tech_stack.png                       # Multi-category Technology Badges
│   └── huggingface/                         # Backend Microservice Source Artifacts
│       ├── Dockerfile                       # Python 3.10-slim Container Definition (14 lines, 356 B)
│       ├── app.py                           # FastAPI / Gemini-2.5-Flash Microservice (95 lines, 3.6 KB)
│       ├── requirements.txt                 # Pinned Dependencies (fastapi, uvicorn, pydantic, genai)
│       └── Dashboard_view.png               # Hugging Face Space Runtime Telemetry
└── static/                                  # Static Asset & Document Distribution Repository
    ├── profile.jpg                          # Profile Photograph (260x260 Eager Load)
    ├── aditya_hegde_swe_resume.pdf          # Software Engineering & Systems Resume
    ├── aditya_hegde_aiml_resume.pdf         # AI / ML Infrastructure & Computer Vision Resume
    ├── aditya_hegde_research_resume.pdf     # Academic & Research Publication Resume
    └── aditya_hegde_master_resume.pdf       # Comprehensive Master Curriculum Vitae
```
