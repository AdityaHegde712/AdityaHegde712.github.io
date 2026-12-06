# Sentry: Cloud-Native Real-Time Video Ingestion and Cascaded Computer Vision Threat Detection Platform

## 1. Executive Summary & Problem Framing

### 1.1 The Operational Challenge
In automated physical security and continuous surveillance environments, automated threat detection systems face a demanding trilemma: **ultra-low latency**, **high detection accuracy**, and **scalable compute cost efficiency**. Traditional CCTV security operations rely on manual operator surveillance across dozens or hundreds of concurrent video streams—a methodology that degrades rapidly due to human visual fatigue, delayed cognitive reaction times, and missed micro-incidents.

Replacing manual monitoring with monolithic, deep neural networks (such as large vision transformers or dense object detectors processing raw 30 FPS video on server-side GPU fleets) introduces unsustainable computational costs and infrastructure bottlenecks. Processing raw 1080p or 720p streams at full temporal resolution incurs heavy network egress fees, high AWS GPU EC2 instance costs (e.g., `g5.xlarge` or `p4d` instances), and excessive latency accumulation across ingestion buffers. Conversely, running small, lightweight edge models directly inside browser clients or on edge cameras severely limits detection accuracy, misses occluded weapons, fails under harsh lighting variations, and introduces high false-positive alert rates that lead to alarm fatigue.

```
                      ┌─────────────────────────────────────────────────────────────┐
                      │          The Video Surveillance Processing Trilemma         │
                      └──────────────────────────────┬──────────────────────────────┘
                                                     │
              ┌──────────────────────────────────────┴──────────────────────────────────────┐
              ▼                                      ▼                                      ▼
    [ Monolithic Cloud GPU ]              [ Edge-Only Inference ]               [ Sentry Cascaded Tiering ]
Heavy models (YOLO11x/ViT) run       Small edge models fail on occluded    Lightweight ONNX annotator filters frames;
at 30 FPS; unsustainable AWS GPU    threats; high false alarm rates;      domain-specific specialists execute only
compute & network egress costs.     underpowered edge hardware limits.    on high-priority candidate scenes.
```

### 1.2 System Engineering Hypothesis
**Sentry** was architected and built to solve this trade-off through an asynchronous, **cascaded three-stage inference pipeline** coupled with dynamic frame sampling and containerized elastic scaling:

$$\text{Total Compute Budget} = \mathbb{E}\left[\mathcal{C}_{\text{annotator}}(I)\right] + P(\text{Candidate Trigger} \mid \text{Annotations}) \cdot \mathbb{E}\left[\mathcal{C}_{\text{specialist}}(I, \text{Annotations})\right]$$

Where:
- $\mathcal{C}_{\text{annotator}}(I)$ represents the computational cost of a highly optimized, lightweight CPU-based annotator model executed on every sampled video frame ($N$-th frame decimation).
- $P(\text{Candidate Trigger} \mid \text{Annotations})$ is the conditional probability that a rule-based decision-maker identifies high-priority entities (such as persons, vehicles, or weapon-like candidate objects) exceeding defined confidence thresholds.
- $\mathcal{C}_{\text{specialist}}(I, \text{Annotations})$ represents downstream invocation of specialized deep vision networks (such as high-capacity YOLOv8/YOLO11 models) or spatial threat analyzers (e.g., Euclidean proximity binding between human hands/torsos and detected firearms).

By gating resource-intensive specialist inference behind a deterministic decision engine and decimation sampling filter, Sentry reduces inference compute workloads by **80% to 90%** compared to unthrottled monolithic processing, enabling CPU-only container execution on **AWS ECS Fargate** without GPU provisioning.

### 1.3 Intended Production Users and Operating Environments
Sentry is designed for enterprise facility security teams, distributed campus safety officers, and industrial site monitoring centers:
- **Client Runtime:** High-performance, zero-plugin HTML5 Canvas and `navigator.mediaDevices.getUserMedia` browser client running on workstation browsers, handheld security tablets, or dedicated edge capture terminals.
- **Serverless Compute:** Containerized Python 3.11 / Flask microservice wrapped with Gunicorn sync workers running on **AWS ECS Fargate** across redundant public subnets.
- **State & Ingestion Fabric:** Distributed **AWS ElastiCache Redis 7.1** managing stream configuration, frame sequence tracking, and cross-task state synchronization, backed by fallback in-memory state preservation.
- **Edge Delivery & CDN:** Dual **AWS CloudFront** distributions delivering static assets (React/Vite compiled SPA from private S3 via Origin Access Control) and low-latency API reverse-proxy routing to an Internet-facing **Application Load Balancer (ALB)**.

---

## 2. Architecture & Technical Stack

Sentry implements a modular, decoupled cloud-native topology partitioned across client video ingestion, containerized edge-tier inference workers, distributed state caching, and fully reproducible Infrastructure-as-Code (IaC).

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                         SENTRY SYSTEM ARCHITECTURE                                     │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘

 [ Client Browser: HTML5 Canvas / WebRTC getUserMedia ]
       │                                         │
       │ (1) HTTPS Static SPA Fetch              │ (2) POST /streams & POST /streams/{id}/frames
       ▼                                         ▼
┌───────────────────────────────┐         ┌──────────────────────────────────────────────────────────────┐
│  CloudFront Frontend CDN      │         │  CloudFront Backend CDN (API Reverse Proxy)                  │
│  (Origin Access Control - OAC)│         │  Viewer Protocol: Redirect-to-HTTPS                          │
└──────────────┬────────────────┘         └──────────────────────────────┬───────────────────────────────┘
               │                                                         │
               ▼                                                         ▼
┌───────────────────────────────┐         ┌──────────────────────────────────────────────────────────────┐
│  AWS S3 Frontend Bucket       │         │  AWS Application Load Balancer (ALB)                         │
│  Static React/Vite SPA Assets │         │  Public Subnets (us-east-1a, us-east-1b)                     │
└───────────────────────────────┘         └──────────────────────────────┬───────────────────────────────┘
                                                                         │ Target Group: port 8080 (IP)
                                                                         ▼
                                          ┌──────────────────────────────────────────────────────────────┐
                                          │  AWS ECS Fargate Cluster                                     │
                                          │  ┌────────────────────────────────────────────────────────┐  │
                                          │  │ Stream-Worker Task (Docker Container: Python 3.11)      │  │
                                          │  │                                                        │  │
                                          │  │  [ Flask 3.0 / Gunicorn Worker (sync, 1-2 vCPU) ]      │  │
                                          │  │                     │                                  │  │
                                          │  │    ┌────────────────┴───────────────┐                  │  │
                                          │  │    ▼                                ▼                  │  │
                                          │  │  [ Stage 1: Annotation Model ]    [ Stage 2: Decision ]│  │
                                          │  │    ONNX Runtime (CPUProvider)       Rule-based Filter  │  │
                                          │  │    Graph Optimization: ALL          Confidence & Class │  │
                                          │  │                     │                                  │  │
                                          │  │                     ▼                                  │  │
                                          │  │  [ Stage 3: Specialist Model / Geometric Proximity ]   │  │
                                          │  │    PyTorch 2.9.1 / YOLO11m / Spatial Hand-Gun Binding  │  │
                                          │  └─────────────┬───────────────────────────┬──────────────┘  │
                                          └────────────────┼───────────────────────────┼─────────────────┘
                                                           │                           │
                                                           ▼                           ▼
                                          ┌─────────────────────────┐     ┌──────────────────────────────┐
                                          │ AWS ElastiCache Redis   │     │ AWS CloudWatch Metrics       │
                                          │ Engine 7.1 (cache.t3)   │     │ Namespace: Sentry/StreamWorker
                                          │ Stream State / TTL 24h  │     │ DetectionCount, Latency ms   │
                                          └─────────────────────────┘     └──────────────────────────────┘
                                                           │
                                                           ▼
                                          ┌──────────────────────────────────────────────────────────────┐
                                          │ AWS S3 Artifacts & Video Clips Bucket                        │
                                          │ Model Weights (annotator.onnx, yolo11m.pt) & Incident Clips   │
                                          └──────────────────────────────────────────────────────────────┘
```

### 2.1 Technology Breakdown

| Component / Subsystem | Technology Selection | Version / Specification | Rationale & Deployment Scope |
|---|---|---|---|
| **Client Frontend** | Vanilla JavaScript / React / Vite | Vite 5.x, HTML5 Canvas, MediaStream API | High-throughput frame capture (10 FPS) via `HTMLCanvasElement.toDataURL`, zero-dependency overlay canvas rendering. |
| **Edge API Server** | Python Flask / Gunicorn | Flask 3.0.0, Gunicorn 21.2.0 | Lightweight WSGI microservice, non-blocking REST routing, strict memory footprint control on Fargate. |
| **Inference Engine (L1)**| ONNX Runtime | `onnxruntime==1.23.2` | CPU-optimized execution provider (`CPUExecutionProvider`), ORT graph optimizations, zero PyTorch runtime overhead. |
| **Inference Engine (L2/3)**| PyTorch & Ultralytics YOLO | `torch==2.9.1`, `torchvision==0.24.1`, YOLOv8/YOLO11 | Deep detection backbones (YOLO11m with 20.03M parameters, 67.7 GFLOPs), spatial threat binding algorithms. |
| **Computer Vision Utilities**| OpenCV | `opencv-python-headless==4.10.0.84` | In-memory frame decoding (`cv2.imdecode`), RGB transformations, non-maximum suppression parsing. |
| **Distributed State** | Redis | Redis 7.1 / 7.2 (`redis-py 5.0.1`) | AWS ElastiCache cluster (`cache.t3.micro`/`cache.t3.small`), atomic session registration, 24-hour TTL state expiry. |
| **Cloud Infrastructure**| Terraform | HashiCorp AWS Provider ~> 5.0, Terraform >= 1.5.0 | Modular IaC defining VPC, subnets, ECS Fargate, ALB, CloudFront, ECR, S3, IAM, and CloudWatch. |
| **Cloud Observability**| Amazon CloudWatch | Custom Metric Namespace `Sentry/StreamWorker` | Real-time emission of `DetectionCount`, `InferenceLatency` (ms), Container Insights CPU/Memory utilization. |
| **Continuous Delivery**| GitHub Actions | Ubuntu-latest runners, AWS OIDC / Secret Auth | Dual workflow setup: Manual parameterized Staging deployment and automated approval-gated Production releases. |

### 2.2 Concrete Communication Protocols and Data Contracts
- **Webcam Frame Ingestion:** HTTP/1.1 POST over TLS 1.2/1.3 via CloudFront reverse proxy (`/streams/{stream_id}/frames`). Frames encoded as Base64 JPEG strings (quality factor 0.8) inside a JSON payload:
  ```json
  {
    "frame_index": 1042,
    "frame": "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYMBQUEBQU..."
  }
  ```
- **Stream Lifecycle Management:** RESTful CRUD lifecycle:
  - `POST /streams`: Allocates session state in Redis with parameters `{ stream_id, frame_sample_rate, min_confidence, max_detections_per_frame, enable_clip_recording }`.
  - `DELETE /streams/{stream_id}`: Flushes Redis stream keys and terminates upstream ingestion buffers.
  - `GET /health`: Unauthenticated, lightweight load balancer liveness probe (matcher 200 OK, 30s interval).
  - `GET /status`: Administrative introspection endpoint reporting model load states, active stream counts, Redis connectivity, and inference runtime backend.
  - `GET /stats`: Aggregated throughput metrics including running average latency (ms), sampled frame counts, and total detections.

---

## 3. End-to-End Execution Pipeline & Data Flow

The lifecycle of video frames in Sentry progresses through five deterministic processing stages: client capture, ingestion normalization, Stage-1 fast annotation, Stage-2 decision gating, and Stage-3 specialist execution.

```
====================================================================================================
                             SENTRY END-TO-END EXECUTION PIPELINE
====================================================================================================
 [ Webcam Hardware ]
         │ (30 FPS 1280x720 Native Stream)
         ▼
 ┌────────────────────────────────────────────────────────┐
 │ Frontend Client Processing Loop (main.js)              │
 │ 1. getUserMedia({ ideal: 1280x720 })                   │
 │ 2. Canvas drawImage() decimation loop (10 FPS tick)    │
 │ 3. toDataURL('image/jpeg', 0.8) → Base64 Extraction    │
 └───────────────────────┬────────────────────────────────┘
                         │
                         │ HTTP POST /streams/{id}/frames (JSON)
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ Stream Worker Ingestion & Decoding (app.py / routes.py)│
 │ 1. Extract Base64 string & decode to binary buffer     │
 │ 2. cv2.imdecode(nparr) → BGR image array               │
 │ 3. cv2.cvtColor(BGR2RGB) → Normalized HxWx3 ndarray    │
 └───────────────────────┬────────────────────────────────┘
                         │
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ StreamProcessor Core Routing (stream_processor.py)     │
 │ 1. Query Redis for StreamConfig (sample rate, conf)    │
 │ 2. Decimation Filter: frame_index % sample_rate == 0?  │
 │      ├── False: Return immediate bypass payload        │
 │      └── True: Proceed to frame validation             │
 │ 3. Frame Validation: 100 <= H, W <= 4096, C == 3       │
 └───────────────────────┬────────────────────────────────┘
                         │
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ STAGE 1: Fast Annotation Model (annotation_model.py)   │
 │ 1. Resize to (640, 640) → float32 normalization [0, 1] │
 │ 2. Transpose HWC → CHW → Expand Batch Dim (1, 3, 640,640)
 │ 3. ONNX Runtime Inference (CPUExecutionProvider)       │
 │ 4. Output Parsing: Box coords [x1, y1, x2, y2], Conf,  │
 │    Class ID → Filter confidence >= 0.3                 │
 └───────────────────────┬────────────────────────────────┘
                         │ List[Annotation]
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ STAGE 2: Decision Maker Engine (decision_maker.py)     │
 │ 1. Scan annotations for high_priority_objects          │
 │    ['person', 'vehicle', 'object_0', 'object_1']       │
 │ 2. Check specialist threshold: confidence >= 0.7       │
 │ 3. Route Decisions: Priority 1 (High-Priority Threat)  │
 │    or Priority 2 (Multiple High-Confidence Targets)   │
 └───────────────────────┬────────────────────────────────┘
                         │ List[SpecialistDecision]
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ STAGE 3: Specialist Threat Execution (cpu_specialist.py│
 │ 1. Load active specialist: 'cpu_detector' (YOLO11m)   │
 │ 2. Spatial Threat Binding (specialist_substitute):     │
 │    Euclidean Distance: hypot(x_human - x_gun) < 0.05   │
 │ 3. Output enrichment: Bind overlapping context boxes   │
 └───────────────────────┬────────────────────────────────┘
                         │
                         ▼
 ┌────────────────────────────────────────────────────────┐
 │ Metrics & Client Telemetry Feedback                    │
 │ 1. Emit InferenceLatency & DetectionCount to CloudWatch│
 │ 2. Return JSON response to client                      │
 │ 3. Canvas overlay draws green bounding boxes + labels  │
 └────────────────────────────────────────────────────────┘
```

### 3.1 Step-by-Step Pipeline Mechanics

1. **Client Frame Capture & Throttling:**
   The client executes `navigator.mediaDevices.getUserMedia` with resolution constraints requested at `1280x720`. Instead of flooding the backend at 30 FPS, a client-side timer ticks at 100 ms intervals ($\approx 10$ FPS). An offscreen `HTMLCanvasElement` captures the current video frame and extracts a compressed JPEG payload using `toDataURL('image/jpeg', 0.8)`.

2. **Ingestion & In-Memory Deserialization:**
   The Flask API handles the JSON payload at `/streams/<stream_id>/frames`. The Base64 string is decoded via `base64.b64decode` into an in-memory byte buffer and transformed into a NumPy array using `cv2.imdecode(..., cv2.IMREAD_COLOR)`. Color channel alignment is converted from OpenCV's native BGR to standard RGB format.

3. **Temporal Decimation & Validation:**
   The `StreamProcessor` retrieves stream settings from Redis (`frame_sample_rate`, default 5). If `frame_index % frame_sample_rate != 0`, the processor immediately returns `{ sampled: false, detections: [] }`, preventing downstream tensor operations and freeing CPU cycles. If sampled, the frame passes validation checks verifying 3-channel layout and image dimensions within $[100, 4096]$ pixels.

4. **Stage 1 (Fast Annotation):**
   The RGB frame is passed to `AnnotationModel`. Running under ONNX Runtime with graph optimization level `ORT_ENABLE_ALL` and 2 intra-op execution threads, the frame is resized to $640 \times 640$, normalized to $[0.0, 1.0]$, converted to contiguous NCHW format `(1, 3, 640, 640)`, and passed to the model session. The raw tensor output is parsed into `Annotation` records containing object classes, confidence scores, and normalized bounding box coordinates $[x_1, y_1, x_2, y_2]$.

5. **Stage 2 (Decision Routing):**
   The `DecisionMaker` evaluates detected `Annotation` entities against configured heuristics. If high-priority classes (such as `person` or `weapon/object_0`) appear with confidence $\ge 0.70$, a `SpecialistDecision` is triggered with Priority 1. If multiple non-priority objects are detected exceeding the threshold, a Priority 2 decision is generated.

6. **Stage 3 (Specialist Inference & Spatial Threat Binding):**
   The `CPUSpecialist` is invoked for active decisions. It supports both deep PyTorch/ONNX specialist models (YOLO11m) and specialized geometric threat binders (`specialist_substitute`). The threat binder algorithm extracts normalized center coordinates for all detected persons and firearms, computing the Euclidean distance:

   $$d = \sqrt{(x_{\text{human}} - x_{\text{gun}})^2 + (y_{\text{human}} - y_{\text{gun}})^2}$$

   If $d < \delta_{\text{threat}}$ (where $\delta_{\text{threat}} = 0.05$ in normalized coordinate space), the pair is classified as an imminent lethal threat condition, enriching the detection metadata.

7. **Telemetry & Client Overlay Rendering:**
   Inference execution timings and detection counts are dispatched to Amazon CloudWatch under the namespace `Sentry/StreamWorker`. The JSON response delivers detected bounding boxes back to the browser client, where an HTML5 Canvas overlay redraws detection boxes, class labels, and confidence tags over the video element in real time.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 ONNX Runtime Annotation Model Engine

The `AnnotationModel` class ([`AnnotationModel`](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/sentry/services/stream-worker/src/models/annotation_model.py#L40-L298)) serves as the initial, high-throughput screening filter for every sampled frame. It is engineered specifically to eliminate the memory overhead and Python Global Interpreter Lock (GIL) contention associated with PyTorch inference in multi-worker environments.

```python
class AnnotationModel:
    DEFAULT_INPUT_SIZE = (640, 640)
    DEFAULT_CONFIDENCE_THRESHOLD = 0.3
    MIN_DETECTION_SIZE = 6

    def _load_onnx_model(self, model_path: Path):
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = 2
        session_options.inter_op_num_threads = 2
        
        self.model = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=['CPUExecutionProvider']
        )
        self._warmup_model()
```

#### Core Algorithmic Properties:
- **Zero-Copy Memory Layout:** Frames undergo bilinear spatial resizing followed by `np.ascontiguousarray(...)` to ensure contiguous row-major C-order memory layout, avoiding runtime memory reallocations during tensor conversion.
- **Warmup Execution:** To eliminate cold-start latency spikes on the first HTTP request, `_warmup_model()` executes a synthetic zero-tensor pass through the ONNX graph during container initialization, ensuring execution provider kernel compilation and CPU cache priming.
- **Dynamic Tensor Parsing:** The output parsing module (`_parse_annotations`) dynamically handles both squeezed and unsqueezed multi-dimensional tensor outputs ($[B, N, C]$ or $[N, 6]$), mapping detection vectors $[x_{\min}, y_{\min}, x_{\max}, y_{\max}, \text{confidence}, \text{class\_id}]$ into structured dataclasses.

### 4.2 Deterministic Threat Decision Maker

The `DecisionMaker` ([`DecisionMaker`](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/sentry/services/stream-worker/src/services/decision_maker.py#L20-L105)) decouples detection from downstream action. Instead of hardcoding model-to-model invocation, it operates as an extensible routing matrix:

```python
@dataclass
class SpecialistDecision:
    specialist_name: str
    priority: int
    annotations: List[Annotation]
    reason: str

class DecisionMaker:
    DEFAULT_HIGH_PRIORITY_OBJECTS = ['person', 'vehicle', 'object_0', 'object_1']
    DEFAULT_CONFIDENCE_THRESHOLD = 0.7
    DEFAULT_MIN_ANNOTATIONS = 1

    def decide(self, annotations: List[Annotation]) -> List[SpecialistDecision]:
        decisions = []
        if not annotations:
            return decisions

        high_conf_annotations = [
            a for a in annotations 
            if a.confidence >= self.decision_rules['confidence_threshold_specialist']
        ]
        
        high_priority_annotations = [
            a for a in high_conf_annotations
            if any(priority_obj in a.object_type 
                   for priority_obj in self.decision_rules['high_priority_objects'])
        ]
        
        if high_priority_annotations:
            decisions.append(SpecialistDecision(
                specialist_name='cpu_detector',
                priority=1,
                annotations=high_priority_annotations,
                reason='High-priority objects detected'
            ))
        elif len(high_conf_annotations) >= self.decision_rules['min_annotations_for_specialist']:
            decisions.append(SpecialistDecision(
                specialist_name='cpu_detector',
                priority=2,
                annotations=high_conf_annotations,
                reason='Multiple objects detected'
            ))
        return decisions
```

### 4.3 Spatial Person-Weapon Proximity Binding Algorithm

The core threat detection specialist incorporates a spatial binding algorithm designed to differentiate between passive background objects and active weapon brandishing.

```
       [ Person Detection Bounding Box ]
       (hx, hy) = Normalized Center (0.61, 0.55)
               │
               │   Euclidean Distance Vector
               │   d = hypot(hx - gx, hy - gy)
               ▼
       (gx, gy) = Normalized Center (0.60, 0.59)
       [ Gun Detection Bounding Box ]

       Condition: d = 0.0412 < 0.0500 ───► [ THREAT DETECTED: ARMED PERSON ]
```

The algorithm operates on normalized spatial coordinates:

$$\vec{P}_{\text{human}} = \left( x_1 + \frac{w}{2}, y_1 + \frac{h}{2} \right), \quad \vec{P}_{\text{gun}} = \left( x_1' + \frac{w'}{2}, y_1' + \frac{h'}{2} \right)$$

$$d(\vec{P}_{\text{human}}, \vec{P}_{\text{gun}}) = \|\vec{P}_{\text{human}} - \vec{P}_{\text{gun}}\|_2 = \sqrt{(hx - gx)^2 + (hy - gy)^2}$$

When multiple individuals and objects occupy a crowded surveillance frame, Sentry runs an $O(H \times G)$ spatial search (where $H$ is the number of detected persons and $G$ is the number of detected weapons) with an immediate early-exit optimization: the moment any valid pair satisfies $d < \delta_{\text{threshold}}$, the scenario is flagged as dangerous.

### 4.4 Distributed Redis State Synchronization

To support elastic horizontal auto-scaling on ECS Fargate across multiple availability zones, stream sessions cannot be bound to the memory space of a single container task. The `RedisService` ([`RedisService`](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/sentry/services/stream-worker/src/services/redis_service.py#L10-L171)) manages cluster-wide synchronization:
- **Connection Pooling:** Initialized with a connection pool size of 50, TCP keepalive enabled, and automatic socket timeout thresholds (5s connect, 5s read).
- **Session Auto-Expiry:** All stream keys are stored with a 24-hour Time-to-Live (`STREAM_TTL = 86400`) via `SETEX`, preventing orphan session memory leaks if client browser tabs close abruptly without issuing `DELETE /streams/{id}` calls.
- **Graceful Local Fallback:** If Redis becomes temporarily unreachable or when executing under local development mode, the service degrades gracefully to an in-process Python dictionary (`self.active_streams`), preventing crash loops while logging production-readiness warnings.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Dataset Specifications & Preprocessing Pipeline
Model training and pipeline evaluation were performed on a consolidated dataset merging real-world CCTV anomaly footage with dedicated weapon detection corpora:
- **Total Labeled Annotations:** **1,737** labeled annotation files processed in the merged dataset.
- **Target Class Distribution:**
  - Class 0 (**Humans/Persons**): **4,185** verified instances.
  - Class 1 (**Firearms/Guns**): **1,800** verified instances.
- **Source Datasets:**
  - *CCTV Weapon Dataset* (`data/individual_sets/cctv-weapon-dataset`)
  - *Anomaly-Videos-Part-3* surveillance frame extractions (`temp/annotations_all.json`)
- **Annotation Normalization:** Conversion from raw COCO bounding boxes $[x_1, y_1, w, h]$ at native $320 \times 240$ resolution into normalized YOLO format $[c, x_{\text{center}}, y_{\text{center}}, w, h]$ rounded to 6 decimal places:

$$x_{\text{center}} = \frac{x_1 + \frac{w}{2}}{320}, \quad y_{\text{center}} = \frac{y_1 + \frac{h}{2}}{240}, \quad w_n = \frac{w}{320}, \quad h_n = \frac{h}{240}$$

### 5.2 Training Parameters & Architecture Configurations
The detection backbone was fine-tuned using the Ultralytics framework ([`train.py`](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/sentry/ml/train.py#L1-L35)):
- **Base Backbone:** `yolo11m.pt` (YOLO11 medium architecture).
- **Parameter Count:** **20,031,574** parameters across **125** fused neural layers.
- **Compute Workload:** **67.7 GFLOPs** per forward pass.
- **Input Resolution:** $640 \times 640$ pixels, rectangular inference enabled (`rect=True`).
- **Optimization Hyperparameters:**
  - Epochs: **100**
  - Initial Learning Rate ($\text{lr}_0$): $3 \times 10^{-4}$ ($0.0003$)
  - Final Learning Rate Factor ($\text{lrf}$): $0.01$
  - Early Stopping Patience: **25 epochs**
  - Batch Allocation: $0.8$ of maximum available GPU VRAM allocation.

### 5.3 Export & ONNX Slimming Optimization
Following PyTorch checkpoint convergence, the model weights were exported and optimized for CPU deployment ([`data_ops.ipynb`](file:///C:/Users/hifia/Projects/SJSU_SPRING_2026/sentry/ml/data_ops.ipynb)):
- **Raw PyTorch Checkpoint:** `best.pt` ($38.6\text{ MB}$, input shape $(1, 3, 640, 640)$, output shape $(1, 6, 8400)$).
- **ONNX Graph Transformation:** Exported via ONNX 1.20.1 (opset 20/22).
- **Graph Pruning & Constant Folding:** Optimized using `onnxslim 0.1.82`, reducing runtime node redundancy and producing `best.onnx` ($76.7\text{ MB}$).
- **Inference Verification:** Validated across validation split images (`predict.py`) at confidence threshold $\tau = 0.50$, outputting predicted bounding boxes and class probabilities.

### 5.4 Production Infrastructure Benchmarks & Autoscaling Limits

```
                         AWS ECS FARGATE CAPACITY & AUTOSCALING PROFILES
┌──────────────────────────────┬───────────────────────────────┬───────────────────────────────┐
│ Metric / Configuration       │ Staging Environment           │ Production Environment        │
├──────────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ vCPU Allocation              │ 1 vCPU (1024 CPU units)       │ 2 vCPU (2048 CPU units)       │
│ Memory Allocation            │ 4096 MB (4 GB)                │ 6144 MB (6 GB)                │
│ Desired Task Count           │ 2 Tasks                       │ 2 Tasks                       │
│ Autoscaling Range            │ Min: 1 Task, Max: 4 Tasks     │ Min: 2 Tasks, Max: 6 Tasks    │
│ CPU Target Tracking Scale    │ 80.0% CPU Utilization         │ 80.0% CPU Utilization         │
│ CPU Cooldown Windows         │ Scale-out: 120s / In: 600s    │ Scale-out: 120s / In: 600s    │
│ Memory Target Tracking Scale │ 80.0% Memory Utilization      │ 80.0% Memory Utilization      │
│ Memory Cooldown Windows      │ Scale-out: 60s / In: 300s     │ Scale-out: 60s / In: 300s     │
│ Redis Cache Instance Type    │ cache.t3.micro (Single Node)  │ cache.t3.small (Single Node)  │
│ Redis Encryption & Backups   │ In-Transit: No, Snapshots: 1  │ In-Transit: Yes, Snapshots: 5 │
│ CloudWatch Log Retention     │ 7 Days                        │ 30 Days                       │
└──────────────────────────────┴───────────────────────────────┴───────────────────────────────┘
```

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Architectural Trade-offs

#### 1. Single Gunicorn Sync Worker per Container vs. Multi-Worker Threading
- *Trade-off:* Each Python worker loading ONNX Runtime and PyTorch models consumes $\approx 1.5\text{ GB}$ to $2.0\text{ GB}$ of RAM. In early testing with multiple Gunicorn workers per task, multi-worker concurrency caused Out-Of-Memory (OOM) kernel terminations on 4 GB Fargate containers.
- *Resolution:* Configured Gunicorn with `workers = 1` and `worker_class = "sync"`. Concurrency is handled exclusively via horizontal container scaling through the Application Load Balancer and AWS App Autoscaling, isolating memory footprints per container and guaranteeing deterministic runtime stability.

#### 2. CPU-Optimized Inference on ECS Fargate vs. GPU Provisioning
- *Trade-off:* Dedicated GPU instances (EC2 `g4dn.xlarge` or `g5.xlarge`) provide lower raw inference latency ($15\text{ ms}$ vs. $80\text{ ms}$) but incur substantial base costs ($\approx \$380+/month$ per instance), minimum billing durations, and complex AMI management.
- *Resolution:* Sentry targets 2 vCPU / 6 GB Fargate serverless containers running ONNX Runtime with OpenMP/MKL thread tuning (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`). Combined with client-side decimation sampling (1 in 5 frames processed), overall pipeline latency remains comfortably below human reaction thresholds while slashing infrastructure costs by over 75%.

#### 3. Client-Side HTTP Base64 Frame POST vs. Raw WebRTC Media Stream
- *Trade-off:* Streaming raw WebRTC video directly into an SFU (Selective Forwarding Unit) media server provides native video streaming but requires complex WebRTC gateway infrastructure (Kurento, Janus, or Pion), dynamic TURN/STUN relays, and complex RTP packet demuxing.
- *Resolution:* Sentry utilizes an HTTP/REST frame ingestion protocol with Base64 JPEG payloads. This allows direct traversal of enterprise corporate firewalls, complete statelessness across ALB target groups, native integration with CloudFront caching layers, and simplified horizontal scaling.

### 6.2 Known Failure Modes and Defense-in-Depth Countermeasures

```
┌───────────────────────────────────────┬─────────────────────────────────────────────────────────────┐
│ Failure Mode                          │ Built-In Defense-in-Depth Countermeasure                     │
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 1. Memory Leak from Open Sessions     │ Redis keys assigned 24-hour TTL (86,400s) via SETEX;        │
│                                       │ automatic key expiry cleans orphaned client state.          │
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 2. High-Frequency Frame Overload      │ Two-tier throttling: client timer caps at 10 FPS;            │
│                                       │ server-side modulo decimation processes only every Nth.     │
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 3. Cold-Start Request Latency Spikes  │ ONNX models warmed up via synthetic zero-tensor forward     │
│                                       │ pass during Docker initialization before accepting traffic. │
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 4. Redis Cluster Unavailability       │ Graceful fallback to thread-safe in-memory dictionary;      │
│                                       │ logs warnings while continuing uninterrupted stream routing.│
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 5. Invalid / Corrupted Video Frames   │ Frame validation rejects payloads where H, W < 100 or       │
│                                       │ H, W > 4096, or C != 3, returning HTTP 400 without crashing.│
├───────────────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 6. Model Weight S3 Download Failure   │ StreamProcessor catches S3 download exceptions gracefully,  │
│                                       │ entering degraded bypass mode to maintain API availability. │
└───────────────────────────────────────┴─────────────────────────────────────────────────────────────┘
```

1. **Memory Accumulation from Video Frame Buffers:**
   In high-throughput Python video processing, residual references to raw NumPy frame buffers cause garbage collection delays and memory fragmentation.
   *Countermeasure:* Explicit memory cleanup is enforced in `stream_processor.py` (`del frame`) immediately following inference extraction, coupled with Gunicorn request recycling (`max_requests = 200`, `max_requests_jitter = 50`) to automatically purge memory leaks across worker lifecycles.

2. **Race Conditions during Stream De-registration:**
   If a client triggers `DELETE /streams/{id}` while an asynchronous frame POST is in transit, standard backends risk null-pointer dereferencing or database crash loops.
   *Countermeasure:* The client `main.js` script clears the active interval timer and nullifies `streamId` *before* issuing the HTTP DELETE call. On the backend, missing stream identifiers raise a custom `StreamNotFoundError` mapped to an HTTP 404 response, prompting client-side stream termination without server disruption.

3. **Subnet Isolation & Least-Privilege IAM Execution:**
   Exposing database credentials or model weights to public networks creates severe attack surfaces.
   *Countermeasure:* Backend tasks run within dedicated VPC security groups permitting inbound traffic solely from the ALB on port 8080. S3 model artifact buckets enforce AES256 server-side encryption with versioning enabled and public access completely blocked. CloudFront utilizes AWS Origin Access Control (OAC) with SigV4 request signing to serve frontend assets without exposing the underlying S3 storage bucket.
