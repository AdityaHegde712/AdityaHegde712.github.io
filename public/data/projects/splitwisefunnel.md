# SplitwiseFunnel: Zero-External-Write Financial Ingestion Daemon, Exact-Cent Arithmetic Allocation Engine, and Local Review Pipeline

## 1. Executive Summary & Problem Framing

### 1.1 The Operational Hazard of Shared Living Finances
In shared household living arrangements (typically 4–6 cohabitants), grocery procurement through digital delivery platforms—predominantly **Instacart Walmart** and **Costco Same-Day**—represents the single highest-frequency and most financially contentious source of ledger errors. While consumer expense-sharing platforms like Splitwise provide ledger reconciliation interfaces, the ingestion of receipts into these platforms suffers from critical operational vulnerabilities:
1. **Receipt Ingestion Friction & Data Corruption**: Modern grocery delivery receipts contain dozens of individual SKUs, weight-adjusted unit pricing (e.g., Roma tomatoes weighed at $2.27/lb), composite line-item taxes, variable service fees, fluctuating delivery tips, and promotion credits. Manual calculation and typing of these items into consumer mobile apps creates rounding drift, missed items, and ledger disputes.
2. **Asymmetric Consumption vs. Group Basket Purchases**: Shared grocery orders consistently combine communal staples (cooking oil, spices, cleaning supplies) with exclusive individual purchases (specialty dietary items, personal snacks, prescription items) and sub-group exclusions (e.g., dairy and non-vegetarian items excluded from specific roommates' tabs).
3. **Absence Temporal Overlaps**: Cohabitants frequently travel or reside away from the shared household during specific calendar intervals. An order placed during an absence must automatically and immutably exempt the absent participant from communal goods procured on that date, while preserving their liability for prior periods.
4. **Third-Party API Fragility & Account Security**: Direct automation via consumer retailer DOM scraping, reverse-engineered private retailer APIs, or stored session cookies poses severe security hazards (credential harvesting, CAPTCHA lockouts, terms-of-service violations) and ongoing maintenance failure when vendor presentation layers evolve.
5. **Irreversible External Ledger Writes**: Direct automated API synchronization to production Splitwise accounts risks injecting unreviewed, malformed splits across active household balance sheets, eroding interpersonal trust.

### 1.2 Core System Hypothesis & Technical Objective
`SplitwiseFunnel` solves these problems through a **local-first, review-first, fail-closed financial ingestion daemon and deterministic accounting engine**.

The architectural thesis of `SplitwiseFunnel` is anchored in a strict separation of concerns:
> **"AI interprets; deterministic software accounts."**

The engineering objectives of the platform are:
- **Zero Retailer Scraping & Zero Credentials Stored**: Connects strictly to a user-authorized Gmail account via Google OAuth 2.0 with the read-only scope (`https://www.googleapis.com/auth/gmail.readonly`). It queries only allowlisted senders (`orders@instacart.com`, `no-reply@costco.com`) and exact receipt subject signatures. Raw email bodies, OAuth secrets, refresh tokens, and passwords are never checked into version control or leaked into diagnostics.
- **Fail-Closed Structural HTML Parsing**: Ingests finalized multipart MIME email HTML and extracts order numbers, purchase dates, Visa card last-four digits, PayPal signatures, item-level descriptions, quantities, and dollar totals without heuristic guessing. If an order total fails to reconcile against item sums and residual components, the pipeline terminates immediately with an auditable error state.
- **Cent-Exact Deterministic Integer Arithmetic**: Eliminates floating-point imprecision entirely. All monetary calculations are performed in integer cents using Python's standard `divmod`. Residual line items (taxes, tips, delivery fees, service fees, promotions) are partitioned equally among present participants, with leftover pennies distributed in strict ascending alphabetical order of participant IDs.
- **Deterministic Multi-Tier Allocation Pipeline**: Evaluates participant eligibility through a three-stage filter:
  1. *Temporal Boundary Filtering*: Inclusive local calendar-date absence window exclusion.
  2. *Exact Item White-listing (`include_only`)*: Overrides base eligibility to an explicit subset.
  3. *Exact Item Black-listing (`exclude`)*: Strips explicitly restricted participants.
  4. *Zero-Eligible Abort*: If zero eligible participants remain for any line item, execution fails closed, demanding configuration intervention.
- **Two-Tier Resilient Persistence & Ingestion Caching**: Implements a SHA-256 content-addressed local parsed-receipt cache. Historical date-range queries are retrieved from Gmail once, parsed into normalized JSON fixtures without raw HTML bodies, and cached locally. Subsequent runs, payer resolutions, or rule modifications execute offline instantly against the cache without invoking the Gmail API.
- **Loopback-Only Review Cockpit & Zero External Mutability**: Delivers a zero-write architecture. The FastAPI backend binds exclusively to `127.0.0.1` behind `TrustedHostMiddleware`, rendering copy-ready, human-audited Markdown summaries and validated JSON receipts. External Splitwise synchronization is intentionally gated behind human review.

### 1.3 Intended Production Users & Runtime Topology
- **Primary Operators**: Household financial managers and cohabitants managing shared expenses across multi-tenant housing units.
- **Runtime Topology**:
  - *CLI Operating Mode*: Standalone, headless batch execution via `python -m src.cli` with interactive stdin prompts for resolving unmapped payment instruments, plus offline cached execution (`--from-cache`, `--cache-dir`) that allocates cached receipts without initializing Gmail or OAuth.
  - *Web Operating Mode*: Local loopback microservice via `python -m src.web.server` (FastAPI + Uvicorn) bound to `127.0.0.1:8765`, serving a vanilla HTML5/ES6 client-side SPA.
  - *Diagnostics Engine*: Autonomous batch-paced schema discovery tool (`python -m src.diagnostics.discover_instacart_schemas`) analyzing structural variance across historical email corpora without leaking customer PII.
- **Security Envelope**: The system runs entirely within user space on the local workstation. Local audit logs, OAuth tokens, and configurations reside under `%LOCALAPPDATA%\SplitwiseFunnel` and `.gitignore`d local repositories, with comprehensive sensitive-key redaction.

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Pattern: Clean Hexagonal / Ports-and-Adapters Engine
`SplitwiseFunnel` is structured following the Hexagonal (Ports and Adapters) architecture pattern. The pure mathematical and allocation domain is strictly decoupled from outer infrastructure concerns (Gmail API, file system I/O, web servers, CLI arguments).

```mermaid
flowchart TD
    subgraph External Providers & Interfaces
        GmailAPI["Google Gmail v1 REST API<br/>(OAuth 2.0 Read-Only)"]
        Browser["Local Web Client<br/>(http://127.0.0.1:8765)"]
        Terminal["Operator Console<br/>(Interactive CLI)"]
    end

    subgraph Driving Adapters
        CLIModule["CLI Controller<br/>(src/cli.py)"]
        FastAPIServer["FastAPI / Uvicorn Server<br/>(src/web/app.py & server.py)"]
    end

    subgraph Application & Workflow Orchestration
        WorkflowEngine["Application Workflow Orchestrator<br/>(src/app/workflow.py)"]
        ReceiptCache["SHA-256 Ingestion Cache<br/>(src/app/receipt_cache.py)"]
        ConfigManager["Atomic Configuration Manager<br/>(src/app/config.py)"]
        ResultBuilder["Auditable Result Assembler<br/>(src/app/results.py)"]
    end

    subgraph Core Domain [Pure, Zero-Dependency Business Logic]
        AllocationEngine["Exact-Cent Allocation Engine<br/>(src/domain/allocate.py)"]
        HTMLParsers["Fail-Closed Tree Parsers<br/>(src/parsers/receipts.py)"]
    end

    subgraph Driven Adapters [Infrastructure & Observability]
        GmailClient["Gmail Retrieval Client<br/>(src/gmail/client.py)"]
        GmailAuth["OAuth Installed App Flow<br/>(src/gmail/auth.py)"]
        FilterEngine["Receipt Signature Filter<br/>(src/gmail/receipt_filters.py)"]
        StructuredLogger["WindowsSafe Rotating Logger<br/>(src/observability/logging.py)"]
        FileSystem[("Local Storage<br/>data/household.json<br/>data/receipt_ingestions/<br/>results/")]
    end

    Browser -->|HTTP REST / JSON| FastAPIServer
    Terminal -->|Argv / Stdin| CLIModule

    FastAPIServer --> WorkflowEngine
    FastAPIServer --> ConfigManager
    FastAPIServer --> ReceiptCache
    CLIModule --> WorkflowEngine
    CLIModule --> ConfigManager

    WorkflowEngine --> GmailClient
    WorkflowEngine --> ReceiptCache
    WorkflowEngine --> HTMLParsers
    WorkflowEngine --> AllocationEngine
    WorkflowEngine --> ResultBuilder

    GmailClient --> GmailAuth
    GmailClient --> FilterEngine
    GmailClient -->|HTTPS RFC 2822 / MIME| GmailAPI

    ConfigManager --> FileSystem
    ReceiptCache --> FileSystem
    ResultBuilder --> FileSystem
    StructuredLogger --> FileSystem
```

### 2.2 Complete Technology Breakdown
- **Core Runtime**: Python 3.12+ (CPython) leveraging modern type annotations (`from __future__ import annotations`, `typing.Final`, `collections.abc.Mapping`, `collections.abc.Sequence`).
- **Web Microframework**:
  - `FastAPI` (>=0.115, <1.0): Asynchronous ASGI framework providing OpenAPI schema validation, custom exception handlers, and dependency injection.
  - `Starlette` / `Pydantic`: Request model validation, trusted host middleware, and static file serving.
  - `Uvicorn` (>=0.30, <1.0): High-performance ASGI web server worker binding strictly to loopback interfaces.
- **Google Cloud & Identity Platform**:
  - `google-api-python-client` (>=2.0, <3.0): Typed client for Gmail API v1 (`users.messages.list`, `users.messages.get`).
  - `google-auth-httplib2` (>=0.2, <1.0): Transport binding for OAuth 2.0.
  - `google-auth-oauthlib` (>=1.2, <2.0): Desktop client flow handler (`InstalledAppFlow.from_client_secrets_file`) running local callback listeners on dynamic loopback ports (`port=0`).
- **HTTP & Parsing Infrastructure**:
  - `httpx2` (>=2.0, <3.0): Async HTTP test client and diagnostic runner.
  - Standard Library `html.parser.HTMLParser`: Custom hierarchical DOM node walker (`_ReceiptHtmlParser`, `_SchemaParser`) implemented without external C-extensions or vulnerable external dependencies (e.g., BeautifulSoup, lxml).
- **Storage, Concurrency & Cryptography**:
  - `hashlib.sha256`: Deterministic digest generation for selection-specific caching.
  - `tempfile.mkstemp` + `os.replace`: POSIX- and Windows-compliant atomic file write cycles for local configuration and cache files.
  - Custom `_WindowsSafeRotatingFileHandler`: Extends Python's `RotatingFileHandler` to force handle deallocation on Windows NT systems, avoiding file-lock collisions during test teardown.
- **Testing & Verification**:
  - `unittest`: Python standard test framework utilizing strict dependency mocking and fixture-driven contract testing.

### 2.3 Concrete Communication Protocols & Signatures
- **Local Web API**: REST over HTTP/1.1 on `127.0.0.1:8765`.
  - JSON payloads encoded in UTF-8.
  - Custom Header: `X-Correlation-ID` injected into request state, propagated across logs, and echoed back in all HTTP responses.
- **External Gmail API**: HTTPS REST over TLS 1.3 to `https://gmail.googleapis.com/gmail/v1/users/me/messages`.
  - Message query format:
    $$\text{q} = \text{after:YYYY/MM/DD before:YYYY/MM/DD } \{ \text{from:sender } \text{subject:"..."} \}$$
  - Full RFC 2822 payload retrieval with base64url payload decoding (`format="full"`).
- **Exact Receipt Signatures**:
  | Vendor Identifier | Verified Sender Header | Validated Subject Line Signatures |
  | :--- | :--- | :--- |
  | `walmart_online` | `orders@instacart.com` | `Your Instacart order receipt`<br/>`Instacart Order Receipt` |
  | `costco_same_day` | `no-reply@costco.com` | `Your Costco order receipt` |

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Step-by-Step Execution Lifecycle
The execution lifecycle of `SplitwiseFunnel` traverses six rigorous stages from raw mailbox query to human-verifiable markdown summary.

```mermaid
sequenceDiagram
    autonumber
    actor User as Operator / Browser
    participant API as FastAPI / CLI Adapter
    participant Cache as SHA-256 Receipt Cache
    participant Gmail as Gmail API v1
    participant Parser as Fail-Closed HTML Parser
    participant Workflow as Workflow Orchestrator
    participant Alloc as Exact-Cent Allocator
    participant Storage as File Storage (JSON / MD)

    User->>API: Initiate Run (start_on, end_on, vendors, [manual_payer])
    API->>Cache: Check load_cached_ingestion(digest)
    alt Cache Hit (digest exists & matches selection)
        Cache-->>API: Return cached parsed records
    else Cache Miss
        API->>Gmail: Authenticate via OAuth 2.0 (GMAIL_READONLY_SCOPE)
        API->>Gmail: users().messages().list(userId='me', q=vendor_query)
        Gmail-->>API: Message References [id, threadId]
        loop For each message reference
            API->>Gmail: users().messages().get(id, format='full')
            Gmail-->>API: Full message payload (headers + parts)
            API->>API: Verify exact from: and subject: match
            API->>API: Decode base64url HTML body
            API->>Parser: parse_receipt_email(vendor, html)
            Parser-->>API: Normalized Receipt Dict
        end
        API->>Cache: save_ingestion(atomic write receipt_ingestion_{hash}.json)
    end

    API->>Workflow: process_cached_receipts(records, config)
    loop For each parsed receipt record
        Workflow->>Workflow: Check payment_last_four vs household.json
        alt Unknown Payment Instrument (Unmapped Visa / PayPal)
            Workflow-->>API: Raise UnknownPaymentMappingError
            API-->>User: HTTP 409 Conflict (Payer Resolution Prompt)
        else Card Mapped or Manual Payer Supplied
            Workflow->>Alloc: allocate_receipt(receipt, config)
            Alloc->>Alloc: Filter absentees (inclusive ISO date)
            Alloc->>Alloc: Apply include_only and exclude rules
            Alloc->>Alloc: divmod(item_cents, |eligible|)
            Alloc->>Alloc: Calculate residual = final_total - sum(items)
            Alloc->>Alloc: divmod(residual_cents, |present|)
            Alloc-->>Workflow: Exact Allocation Dict
            Workflow->>Workflow: build_result (reconcile totals == final_total)
            Workflow->>Storage: write_result_files (receipt_result_*.json & receipt_summary_*.md)
        end
    end
    Workflow-->>API: Completed Result List
    API-->>User: Rendered Markdown Summaries & JSON Audits
```

### 3.2 Data Representations & Intermediate Formats

#### 3.2.1 Local Configuration Schema (`data/household.json`)
The source of truth for the household model is stored as a validated, atomic JSON document:
```json
{
  "participant_ids": [
    "aditya_hegde",
    "kushagra_bainsla",
    "himanshu_jain",
    "krishna_mula",
    "nitish_kumar"
  ],
  "payment_mappings": [
    {
      "last_four": "4592",
      "payer_id": "aditya_hegde"
    },
    {
      "last_four": "3867",
      "payer_id": "kushagra_bainsla"
    }
  ],
  "absences": [
    {
      "participant_id": "himanshu_jain",
      "starts_on": "2026-09-15",
      "ends_on": "2026-09-18"
    }
  ],
  "rules": [
    {
      "match_description": "apples",
      "include_only": ["nitish_kumar"]
    },
    {
      "match_description": "organic bananas",
      "exclude": ["himanshu_jain"]
    }
  ]
}
```

#### 3.2.2 Normalized Intermediate Receipt Fixture (Post-Parsing)
Raw HTML bodies are converted into this lightweight, redacted structure before caching:
```json
{
  "receipt_id": "1a0bc28601af49a1",
  "retailer": "walmart_online",
  "purchase_date": "2026-09-19",
  "final_total_cents": 3155,
  "items": [
    {
      "description": "Great Value Natural Spring Water (1 gal)",
      "quantity": 12,
      "amount_cents": 1644
    },
    {
      "description": "Roma Tomato Bag (2 lb)",
      "quantity": 2,
      "amount_cents": 454
    }
  ],
  "payment_method": "visa",
  "payment_last_four": "4592"
}
```

#### 3.2.3 Final Auditable Result JSON (`results/receipt_result_*.json`)
```json
{
  "receipt": {
    "receipt_id": "1a0bc28601af49a1",
    "retailer": "walmart_online",
    "purchase_date": "2026-09-19",
    "final_total_cents": 3155,
    "payment_method": "visa",
    "payment_last_four": "4592"
  },
  "payer": {
    "participant_id": "aditya_hegde",
    "resolution": "card_last_four"
  },
  "allocation": {
    "items": [
      {
        "description": "Great Value Natural Spring Water (1 gal)",
        "quantity": 12,
        "amount_cents": 1644,
        "shares_cents": {
          "aditya_hegde": 329,
          "kushagra_bainsla": 329,
          "himanshu_jain": 329,
          "krishna_mula": 329,
          "nitish_kumar": 328
        }
      }
    ],
    "residual_shares_cents": {
      "aditya_hegde": 93,
      "kushagra_bainsla": 92,
      "himanshu_jain": 92,
      "krishna_mula": 92,
      "nitish_kumar": 92
    },
    "total_allocated_cents": 3155
  },
  "participant_totals_cents": {
    "aditya_hegde": 633,
    "kushagra_bainsla": 632,
    "himanshu_jain": 631,
    "krishna_mula": 631,
    "nitish_kumar": 628
  }
}
```

#### 3.2.4 Copy-Ready Splitwise Markdown (`results/receipt_summary_*.md`)
```markdown
# Receipt 1A0BC28601AF49A1

- Retailer: Walmart Online
- Purchase date: 2026-09-19
- Paid by: Aditya Hegde
- Receipt total: $31.55

## Per-person totals

- Aditya Hegde: $6.33
- Kushagra Bainsla: $6.32
- Himanshu Jain: $6.31
- Krishna Mula: $6.31
- Nitish Kumar: $6.28

## Item allocation

- Great Value Natural Spring Water (1 gal) — Aditya Hegde $3.29, Kushagra Bainsla $3.29, Himanshu Jain $3.29, Krishna Mula $3.29, Nitish Kumar $3.28
- Roma Tomato Bag (2 lb) — Aditya Hegde $0.91, Kushagra Bainsla $0.91, Himanshu Jain $0.91, Krishna Mula $0.91, Nitish Kumar $0.90

## Receipt-level residual

- Aditya Hegde $0.93, Kushagra Bainsla $0.92, Himanshu Jain $0.92, Krishna Mula $0.92, Nitish Kumar $0.92
```

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Exact-Cent Integer Allocation Engine (`src/domain/allocate.py`)

#### 4.1.1 Mathematical Formulation of Cent Splitting
Let $A \in \mathbb{Z}$ represent the total monetary amount of a line item or residual expressed in integer cents ($A = \text{round}(P \times 100)$, where $P \in \mathbb{R}_{\ge 0}$ is the decimal dollar amount).

Let $P_{\text{job}} = (p_1, p_2, \dots, p_N)$ be the globally configured, ordered tuple of participant identifiers.

**Stage 1: Temporal Absence Window Exclusion**  
Let $D_{\text{order}} \in \text{ISO-8601 Date}$ be the purchase date of the receipt. The set of present participants $P_{\text{present}} \subseteq P_{\text{job}}$ is defined by:
$$P_{\text{present}} = \{ p \in P_{\text{job}} \mid \forall (s_i, e_i) \in \text{Absences}(p), \neg(s_i \le D_{\text{order}} \le e_i) \}$$
If $|P_{\text{present}}| = 0$, the engine halts and throws `AllocationError("No present participants can receive this receipt.")`.

**Stage 2: Exact Description Rule Application**  
For each line item $k$ with description string $S_k$, the normalized description is:
$$\tilde{S}_k = \text{casefold}(\text{collapse\_spaces}(\text{strip}(S_k)))$$
Let $\mathcal{R}_k$ be the subset of configured rules matching $\tilde{S}_k$. The eligible participant set $E_k \subseteq P_{\text{present}}$ is evaluated sequentially:
1. Base initialization:
   $$E_k^{(0)} = P_{\text{present}}$$
2. Whitelist replacement (`include_only`):
   $$E_k^{(1)} = \begin{cases} E_k^{(0)} \cap \mathcal{W}_k & \text{if } \exists r \in \mathcal{R}_k \text{ with include\_only } \mathcal{W}_k \\ E_k^{(0)} & \text{otherwise} \end{cases}$$
3. Blacklist subtraction (`exclude`):
   $$E_k^{(2)} = E_k^{(1)} \setminus \bigcup_{r \in \mathcal{R}_k} \mathcal{X}_r$$
4. Invariant Assertion:
   $$|E_k^{(2)}| \ge 1 \quad \forall k$$
   If $|E_k^{(2)}| = 0$, the system raises `AllocationError(f"No eligible participants remain for item: '{S_k}'.")`.

**Stage 3: Integer Division & Deterministic Leftover Allocation**  
Let $M = |E_k^{(2)}|$ be the number of eligible recipients ordered according to their index in the master configuration $P_{\text{job}}$.
Using integer division with remainder:
$$q = \lfloor |A| / M \rfloor, \quad r = |A| \pmod M$$
The signed allocation $s(p_j)$ for the $j$-th eligible participant ($j \in \{0, 1, \dots, M-1\}$) is:
$$s(p_j) = \text{sgn}(A) \times \left( q + \mathbb{I}(j < r) \right)$$
where $\mathbb{I}(\cdot)$ is the indicator function and $\text{sgn}(A) \in \{-1, 1\}$.

This guarantees exact arithmetic conservation:
$$\sum_{j=0}^{M-1} s(p_j) = A$$
Leftover cents ($r < M$) are allocated to the first $r$ participants in ascending order of their definition in `config.participant_ids`.

**Stage 4: Receipt-Level Residual Partitioning**  
The gross line-item sum is:
$$A_{\text{items}} = \sum_{k=1}^K A_k$$
The receipt residual $A_{\text{residual}}$ encapsulates composite sales tax, delivery charges, express platform fees, driver tips, and order-level promotional deductions:
$$A_{\text{residual}} = A_{\text{final\_total}} - A_{\text{items}}$$
$A_{\text{residual}}$ is distributed across all present participants $P_{\text{present}}$ using the same integer division algorithm:
$$q_{\text{res}} = \lfloor |A_{\text{residual}}| / |P_{\text{present}}| \rfloor, \quad r_{\text{res}} = |A_{\text{residual}}| \pmod{|P_{\text{present}}|}$$
Every penny of sales tax, tip, and delivery fee is reconciled down to 0 cents drift.

### 4.2 Fail-Closed HTML Tree Parsers (`src/parsers/receipts.py`)
Rather than relying on non-deterministic regex passes across un-tokenized raw email strings or heavy third-party parsing libraries, `SplitwiseFunnel` builds a dedicated, value-free recursive DOM token tree using Python's standard `html.parser.HTMLParser`.

```mermaid
classDiagram
    class HTMLParser {
        +feed(data)
        +close()
        +handle_starttag(tag, attrs)
        +handle_endtag(tag)
        +handle_data(data)
    }

    class _Node {
        +str tag
        +dict~str, str~ attributes
        +list~_Node~ children
        +list~str|_Node~ content
        +text() str
    }

    class _ReceiptHtmlParser {
        +_Node root
        +list~_Node~ _stack
        +handle_starttag(tag, attrs)
        +handle_startendtag(tag, attrs)
        +handle_endtag(tag)
        +handle_data(data)
    }

    HTMLParser <|-- _ReceiptHtmlParser
    _ReceiptHtmlParser *-- _Node : builds DOM of
```

#### 4.2.1 Tree Traversal & Sanitization
`_ReceiptHtmlParser` normalizes void tags (`<br>`, `<img>`, `<meta>`, `<link>`) to prevent stack corruption.
- Tag names and attribute keys are normalized with `.casefold()`.
- Text extraction recursively flattens child nodes and collapses arbitrary runs of whitespace (`\s+` to `' '`).

#### 4.2.2 Retailer Parser Implementations
1. **Walmart Online (`_parse_walmart_receipt`)**:
   - Locates order identifier via `Order ID:\s*#\s*([^\s]+)`. Falls back gracefully to Gmail's RFC 2822 `message_id` if Instacart's newer presentation template omits the text label.
   - Date extraction regex: `was placed on ([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})` parsed via `%B %d, %Y`.
   - Node extraction: Scans for all DOM elements having class `item-row`. From descendants, extracts `item-name` and `item-price`.
   - Quantity extraction regex: `(?:^|\s)(\d+)\s*x\s*\$`. Defaults to 1 if no multiplier is present.
   - Final Total: Extracted after the exact label `Total charged \$[\d,]+(?:\.\d{2})?`.
2. **Costco Same-Day (`_parse_costco_receipt`)**:
   - Date extraction regex: `delivered your order on ([A-Za-z]{3}\s+\d{1,2},\s+\d{4})` parsed via `%b %d, %Y`.
   - Item extraction: Traverses table structures looking for rows matching:
     `^\s*(\d+)\s*x\s*(.+?)\s*(\$[\d,]+(?:\.\d{2})?)\s*$`
   - Final Total: Extracted after the exact label `Total: \$[\d,]+(?:\.\d{2})?`.

#### 4.2.3 Payment Instrument Signature Extraction
Both parsers evaluate payment evidence from the full text body:
- **Visa Detection**: Regex `\bvisa\s+(?:ending\s+in\s+)?(\d{4})\b` (case-insensitive) yields `payment_method = "visa"` and `payment_last_four = match.group(1)`.
- **PayPal Detection**: Regex `\bpaypal(?:\s+card)?\b` yields `payment_method = "paypal"` and `payment_last_four = None`.
- **Zero-Guessing Invariant**: If neither is found or if PayPal is used, `payment_last_four` is strictly `None`. The system refuses to manufacture an identifier.

### 4.3 Content-Addressed Ingestion Cache (`src/app/receipt_cache.py`)
To prevent Gmail API quota exhaustion during development, testing, or multi-step manual payer assignments, all email fetches are mediated by an atomic, content-addressed disk cache.

- **Cache Key Digest**:
  ```python
  selection = {
      "start_on": start_on,
      "end_on": end_on,
      "vendor_ids": sorted(set(vendor_ids))
  }
  digest = hashlib.sha256(
      json.dumps(selection, sort_keys=True, separators=(",", ":")).encode("utf-8")
  ).hexdigest()[:16]
  cache_file = cache_directory / f"receipt_ingestion_{digest}.json"
  ```
- **Privacy Hygiene**: The cache payload stores `CACHE_VERSION = 1`, selection parameters, and the list of parsed receipts with metadata (`message_id`, `vendor_id`, `email_sender`, `email_subject`). **Raw HTML email bodies and MIME parts are strictly excluded.**
- **Atomic Disk Replacement**: All cache updates and config mutations use an atomic write-replace pattern:
  1. `tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")`
  2. Write UTF-8 serialized JSON with trailing newline `\n`.
  3. Close file descriptor.
  4. `os.replace(temporary_path, target)` (guarantees atomic POSIX and Windows rename).

### 4.4 Resilient Payer Resolution State Machine (`src/app/workflow.py`)
When a receipt is processed, the system navigates a strict state machine to resolve the responsible payer.

```mermaid
stateDiagram-v2
    [*] --> InspectReceipt: Record Received
    InspectReceipt --> CheckPaymentMethod: Inspect parsed receipt

    state CheckPaymentMethod {
        [*] --> DetectMethod
        DetectMethod --> VisaFound: Visa detected
        DetectMethod --> PayPalFound: PayPal detected
        DetectMethod --> NoMethod: Unrecognized method
    }

    VisaFound --> QueryConfig: Lookup last_four in household.json
    QueryConfig --> ResolvedCard: last_four found in payment_mappings
    QueryConfig --> UnmappedCard: last_four missing from payment_mappings

    PayPalFound --> CheckManualOverride: Check manual_payer_id
    NoMethod --> CheckManualOverride: Check manual_payer_id
    UnmappedCard --> CheckManualOverride: Check manual_payer_id

    CheckManualOverride --> ResolvedManual: manual_payer_id provided & valid
    CheckManualOverride --> PromptPayerResolution: manual_payer_id is None

    PromptPayerResolution --> HaltCLI: CLI: Stdin prompt (choose/create)
    PromptPayerResolution --> HaltWeb: Web: HTTP 409 Conflict JSON

    HaltCLI --> UpdateConfig: User enters participant
    HaltWeb --> UserResolution: Operator selects payer via UI Modal
    UserResolution --> UpdateConfig: POST /api/v1/household/payment-mappings

    UpdateConfig --> ResolvedCard: Re-execute workflow
    ResolvedCard --> RunAllocation: Proceed to allocate_receipt()
    ResolvedManual --> RunAllocation: Proceed to allocate_receipt()

    RunAllocation --> [*]: Built Result JSON & Markdown
```

- If an unmapped card is encountered:
  - In CLI mode: Execution pauses. `choose_unknown_payer()` presents numbered active participants or accepts `new: Full Name`. It then atomically invokes `append_payment_mapping` or `append_participant_and_payment_mapping` in `household.json` and automatically resumes.
  - In Web mode: The API responds with `HTTP 409 Conflict`, delivering full receipt diagnostic context (`receipt_id`, `purchase_date`, `payment_method`, `last_four`, `participants`, `receipt_source`). The front-end renders a dedicated resolution card, enabling the user to assign the card and re-run without restarting the Gmail query.

### 4.5 Observability & Windows-Safe Logging (`src/observability/logging.py`)
The platform implements enterprise-grade structured observability tailored for desktop runtime resilience.
- **Log Format**: Single-line, compact NDJSON (newline-delimited JSON) format containing `timestamp`, `level: "DEBUG"`, `event: str`, and contextual key-value pairs.
- **Sensitive-Key Recursive Redactor**: Automatically sanitizes nested payloads before serialization. If a key contains any token from `SENSITIVE_KEY_FRAGMENTS` (`email`, `html`, `mime`, `attachment`, `oauth`, `token`, `credential`, `password`, `cookie`, `authorization`, `participant_id`, `payment_last_four`), its value is replaced with `"[REDACTED]"`.
- **The Windows NT File-Lock Countermeasure**: On Windows operating systems, standard Python `RotatingFileHandler` instances retain open OS file handles on `.log` files, causing `PermissionError: [WinError 32]` when test fixtures or temporary directories attempt cleanup. `SplitwiseFunnel` overrides `emit()` via `_WindowsSafeRotatingFileHandler`, explicitly closing and nullifying `self.stream` immediately following each emit operation, ensuring instantaneous release of filesystem handles.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Historical Instacart Schema Discovery Analysis
To assess structural stability across real-world Instacart email templates, the repository contains a dedicated diagnostic scanner (`src/diagnostics/discover_instacart_schemas.py`) which executed against an 8-month historical Gmail archive.

The diagnostic process traversed 233 candidate receipt messages, producing the following empirical dataset:

| Dimension / Metric | Observed Production Value | Engineering Significance |
| :--- | :--- | :--- |
| **Total Gmail Messages Evaluated** | **233** messages | Comprehensive multi-month longitudinal sample. |
| **Exact Signature Mismatches** | **160** messages | Filtered out marketing promos, order confirmations, and driver dispatch emails. |
| **Observed Receipt Messages** | **73** messages | Candidate receipt notifications matching allowlisted sender/subjects. |
| **Successfully Parsed Receipts** | **59** receipts (80.82% of observed) | Reconciled order IDs, dates, line items, and totals down to 0 cents drift. |
| **Parser Rejected (Review Required)** | **14** receipts (19.18% of observed) | Unfinalized intermediate receipts, refund updates, or alternative layouts. |
| **Unique Structural Schema Variants** | **36** variants | Significant DOM variation across Instacart email templates. |
| **Email Body Retention** | **0 bytes** (0.00%) | Complete privacy compliance; zero email text persisted. |

### 5.2 Real-World Backend Diagnostics Benchmark (`backend-last10-20260920`)
A controlled backend diagnostic run was executed across an active 10-day testing window (`2026-09-11` to `2026-09-20`) evaluating 11 retrieved receipts across both `walmart_online` and `costco_same_day`:

- **Run Duration & Ingestion**: 11 receipts retrieved and processed in a single pipeline run.
- **Completed Reconciled Receipts**: 9 receipts (81.8%).
- **Needs Payment Mapping (Review Required)**: 1 receipt (Costco Same-Day order missing last-four payment evidence, properly halted with `payment_last_four: null`).
- **Processing Halts**: 1 receipt halted safely due to an unfinalized delivery adjustment layout (`WorkflowError`).
- **Sample Financial Reconciliation (`receipt_result_20260920T174232Z_001.json`)**:
  - *Order Identifier*: `1a0bc28601af49a1` (Walmart Online)
  - *Purchase Date*: `2026-09-19`
  - *Final Total*: **$31.55** (3,155 cents)
  - *Line-Item Sum*: **$26.94** (2,694 cents across 4 SKUs: Spring Water $16.44, Red Bull $2.64, Whole Milk $3.32, Roma Tomatoes $4.54)
  - *Receipt Residual*: **$4.61** (461 cents of combined taxes, platform fees, and tips)
  - *Participant Count*: 5 cohabitants (`aditya_hegde`, `kushagra_bainsla`, `himanshu_jain`, `krishna_mula`, `nitish_kumar`)
  - *Residual Partitioning*:
    - Aditya: $0.93 (93 cents)
    - Kushagra, Himanshu, Krishna, Nitish: $0.92 each (92 cents $\times$ 4 = 368 cents)
    - Total Residual: $93 + 368 = 461$ cents ($0.00$ cents residual error).
  - *Net Participant Totals*:
    - Aditya Hegde: $6.33
    - Kushagra Bainsla: $6.32
    - Himanshu Jain: $6.31
    - Krishna Mula: $6.31
    - Nitish Kumar: $6.28
    - Grand Total Reconciled: $6.33 + 6.32 + 6.31 + 6.31 + 6.28 = \mathbf{\$31.55}$ (Exactly equals `final_total_cents` 3,155).

### 5.3 Automated Test Suite Architecture
The test suite spans 15 unit/spec modules in `tests/spec/` and 4 Playwright UI integration suites in `tests/integration/`:

```text
tests/spec/
├── test_allocation.py                # Cent arithmetic, remainder distribution, absence filters, keyword/category rules, simulation
├── test_backend_logging.py           # Structured JSON logging, handler safety, formatting
├── test_backend_sample.py            # Diagnostic runner execution, manifest generation
├── test_cli.py                       # CLI argument parsing, offline --from-cache runs, interactive stdin payer resolution, exit codes
├── test_config_and_results.py        # Config loading, rule CRUD, per-payer grand totals, result building, markdown rendering
├── test_gmail_auth.py                # OAuth token loading, refresh flows, client exceptions
├── test_gmail_client.py              # Gmail query construction, message parsing, rate limit translation
├── test_instacart_schema_discovery.py# Token-stream schema extraction, privacy filtering
├── test_manual_receipts.py           # Manual receipt fallback persistence and loading
├── test_observability.py             # Sensitive-key redaction across nested objects
├── test_receipt_cache.py             # Content-addressed cache hashing, hits, misses, corruption handling
├── test_receipt_filters.py           # Strict sender and subject allowlist matching
├── test_receipt_parsers.py           # Walmart and Costco HTML parsers, PayPal vs Visa, missing totals
├── test_web_api.py                   # FastAPI endpoints, rule CRUD & /api/v1/rules/test sandbox, TrustedHost, 409 conflict, 422 validation
└── test_workflow.py                  # End-to-end orchestration, unmapped card exceptions, review halts

tests/integration/
├── test_discover_payment_resolution.py # Playwright UI test for payment instrument resolution
├── test_payer_split_items_ui.py        # Playwright UI test for per-payer grand totals and assigned unique items
├── test_refund_ui.py                   # Playwright UI test for refund linking and adjustments
└── test_rules_sandbox_ui.py            # Playwright UI test for live rule simulation sandbox
```

- **Contract Invariant Verification**:
  - `test_allocates_a_raw_item_equally_after_inclusive_absence_filtering`: Verifies inclusive boundary exclusion.
  - `test_include_only_replaces_the_base_set_and_excludes_then_refine_it`: Confirms rule precedence: `include_only` establishes the candidate set, and `exclude` subtracts from it.
  - `test_allocates_residual_cents_among_present_people_in_configured_order`: Confirms alphabetical penny assignment for residual allocations.
  - `test_fails_closed_when_no_rule_eligible_participant_remains`: Asserts that an over-constrained rule raises `AllocationError` rather than proceeding with 0 participants.
  - `test_marks_paypal_without_inventing_a_card_mapping_key`: Asserts that PayPal payment evidence sets `payment_last_four = None` without fabricating a fallback card string.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Critical Engineering Decisions & Rejected Alternatives

| Architectural Decision | Chosen Strategy | Alternative Rejected | Concrete Rationale & Trade-off Analysis |
| :--- | :--- | :--- | :--- |
| **Receipt Ingestion Vector** | Read-Only Gmail OAuth 2.0 API (`gmail.readonly`) | Direct Retailer Web Scraping (Puppeteer / Playwright) or Reverse-Engineered Retailer APIs | Retailer scraping introduces recurring maintenance failures from anti-bot systems (Cloudflare, PerimeterX), login MFA barriers, and credential leakage risks. Email receipts represent immutable, finalized legal transactions. |
| **External Ledger Synchronization** | Zero-Write Local Review Architecture (Copy-Ready Markdown + JSON) | Direct Live Synchronization via Splitwise API | In household environments, automated writes of incorrect splits destroy trust immediately. Human-in-the-loop verification guarantees accountability while taking under 15 seconds to paste. |
| **Currency Arithmetic** | Integer Cent Math via `divmod` + Leftover Allocation | Floating Point (`float`) or Fixed-Point Decimal Objects | Python's standard `float` introduces binary floating-point rounding errors (e.g., $0.1 + 0.2 \ne 0.3$). Integer cents guarantee that the sum of parts strictly equals the whole, down to the exact penny. |
| **Item Matching Engine** | Exact Raw String Normalization (`casefold` + whitespace collapse) | Fuzzy Matching (Levenshtein) or Semantic LLM Classification | Fuzzy matching or LLM inference introduces non-deterministic categorization drift (e.g., classifying almond milk as dairy). Deterministic string matching ensures 100% predictable rule application. |
| **HTML Parsing Engine** | Standard Library `html.parser.HTMLParser` Custom Tree | BeautifulSoup4 or lxml with XPath | Eliminates binary C-extensions, minimizes container footprint, avoids external dependency vulnerabilities, and provides full control over whitespace normalization and node traversal. |
| **Historical Ingestion Caching** | SHA-256 Content-Addressed Local JSON Cache | SQLite or PostgreSQL Embedded Database | Eliminates database migrations, engine initialization overhead, and locking conflicts. A content-addressed filesystem cache is transparent, inspectable, and trivially portable. |

### 6.2 Failure Modes, Edge Cases & Defense-in-Depth

```mermaid
flowchart TD
    subgraph Ingestion Vulnerabilities
        F1["Gmail Quota Exhaustion / 429 Too Many Requests"]
        F2["MIME Corruption / Missing HTML Part"]
        F3["Unfinalized Order / In-Flight Delivery Adjustments"]
    end

    subgraph Parsing & Data Vulnerabilities
        F4["Instacart Presentation Template Evolution"]
        F5["Missing Payment Evidence (PayPal / Unlisted Card)"]
        F6["Floating Cent Discrepancy (Sum != Total)"]
    end

    subgraph Household Domain Vulnerabilities
        F7["Simultaneous Absence (Zero Present Cohabitants)"]
        F8["Contradictory Item Rules (Zero Eligible Cohabitants)"]
        F9["Windows File Locking Collisions on Rotation"]
    end

    subgraph Defense Countermeasures
        C1["GmailRateLimitError -> HTTP 429 -> Paced Batch Diagnostic Backoff"]
        C2["MIME Part Fallback (html -> plain) -> Fail-Closed ReceiptParseError"]
        C3["ReceiptReviewRequiredError -> HTTP 422 -> Safe Audit Persistence"]
        C4["_extract_order_id Falls Back to RFC 2822 message_id"]
        C5["UnknownPaymentMappingError -> HTTP 409 Conflict -> Modal Resolution"]
        C6["Exact Divmod Integer Partitioning + Strict Result Validation Assertions"]
        C7["AllocationError Raised -> Pipeline Halts Before Allocation"]
        C8["AllocationError Raised -> Explicit Configuration Intervention Demanded"]
        C9["_WindowsSafeRotatingFileHandler Closes Streams Post-Emit"]
    end

    F1 --> C1
    F2 --> C2
    F3 --> C3
    F4 --> C4
    F5 --> C5
    F6 --> C6
    F7 --> C7
    F8 --> C8
    F9 --> C9
```

1. **Gmail Rate Limiting & Quota Depletion (`GmailRateLimitError`)**:
   - *Failure State*: Repeated calls to `users.messages.list` or `users.messages.get` trigger Google API HTTP 429 responses.
   - *Countermeasure*: The `_execute_gmail_request` helper inspects HTTP response statuses and raises `GmailRateLimitError`. The web API intercepts this and emits HTTP 429 with actionable user instructions. Crucially, **no corrupt local cache file is generated**, preventing half-baked selection records. The schema discovery scanner provides configurable pacing via `--batch-size` and `--pause-seconds`.
2. **Missing Payment Evidence / Unmapped Payment Instruments (`UnknownPaymentMappingError`)**:
   - *Failure State*: A Costco receipt paid via an unknown credit card or PayPal provides no card last-four digits.
   - *Countermeasure*: The parser records `payment_last_four = None`. The workflow intercepts this and halts with `UnknownPaymentMappingError`. In the web cockpit, this returns an HTTP 409 Conflict payload containing full receipt context (`receipt_id`, `purchase_date`, `email_sender`, `email_subject`). The operator is presented with a dropdown of existing participants to assign the payment manually, preserving full audit transparency (`payer_resolution: "manual"`).
3. **Template Drift & Order ID Absence**:
   - *Failure State*: Retailers change email HTML templates, omitting the `Order ID: #...` text string.
   - *Countermeasure*: The Walmart parser accepts an optional `fallback_receipt_id`. When the regex match fails, the parser binds the immutable Gmail RFC 2822 `message_id` as the receipt identifier, preventing parsing failures while maintaining deterministic idempotency.
4. **Zero-Eligible Cohabitants on Communal Staples**:
   - *Failure State*: Rules configured to exclude participants leave zero individuals eligible for a procured line item (e.g., all household members marked absent or excluded via restrictive dietary rules).
   - *Countermeasure*: The allocator evaluates $|E_k^{(2)}| = 0$ and immediately aborts with `AllocationError`. The pipeline refuses to silently absorb the cost into general overhead or drop the item, forcing the household manager to review the purchase.
5. **Windows OS Process File Locks**:
   - *Failure State*: In Windows environments, long-running processes or background tests hold active file handles on open log files, blocking file rotation, log inspection, or test sandboxing.
   - *Countermeasure*: `_WindowsSafeRotatingFileHandler` overrides `emit()`, forcing an immediate `stream.close()` and setting `self.stream = None` after every log record. Logging overhead is negligible on local desktop runtimes while eliminating Windows OS file-lock race conditions entirely.
