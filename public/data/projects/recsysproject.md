# RecSysProject: Deep Collaborative Filtering & Sequential Recommendation Benchmark on HotelRec

## 1. Executive Summary & Problem Framing
Recommendation engines operating at web scale face a fundamental tension between explicit rating regression and implicit ranking optimization, especially when constrained by hyper-sparse user interaction graphs and long-tailed catalog distributions. The **RecSysProject** is an exhaustive, comparative research and systems benchmark conducted on the **TripAdvisor HotelRec** dataset—encompassing **50,264,531 raw reviews across 21,891,404 unique users and 365,057 unique hotels** (99.999% global sparsity). 

The core engineering objective was to evaluate whether inductive biases introduced across distinct architectural modalities—specifically **chronological self-attention (SASRec)**, **metadata-augmented heterogeneous graph convolution (LightGCN-HG)**, **aspect-level sub-rating attention (NeuMF-Attn)**, and **frozen dense text-embedding fusion with multi-task regularization (TextNCF Multi-Task)**—can overcome the severe sparsity and cold-start limitations of classic collaborative filtering algorithms (**ItemKNN**, **Generalized Matrix Factorization (GMF)**, and **Global/Item Popularity**).

Through a rigorous three-phase systems lifecycle—consisting of a memory-bounded streaming data pipeline, isolated per-modality variant training, and a downstream **Phase 3 stacked meta-ensemble (LightGBM LambdaRank)**—the project established definitive empirical bounds for hotel recommendation:
- **Primary Sequential Winner:** **SASRec** attained state-of-the-art ranking accuracy across the benchmark, achieving a **Hit Ratio @ 10 (HR@10) of 0.8808** and a **Normalized Discounted Cumulative Gain @ 10 (NDCG@10) of 0.8392**, proving that chronological interaction sequences contain dense, highly localized transition priors that vastly outperform static user-item bipartite graphs.
- **Heterogeneous Graph Propagation:** **LightGCN-HG** augmented the bipartite graph with geographical taxonomy nodes (`g_id`, `region_slug`, `country_slug`), scaling the node space from 73,857 to 86,110 and achieving **HR@10 = 0.7591** and **NDCG@10 = 0.5718** (surpassing vanilla LightGCN's HR@10 = 0.7532).
- **Meta-Ensemble Dynamics & Rating Calibration:** While the Phase 3 LightGBM LambdaRank meta-ensemble demonstrated a phenomenon of **strong-model dilution** on top-$K$ ranking (scoring HR@10 = 0.7739 due to per-user min-max normalization democratizing feature importances across all models), it served as the **only ranking-trained system capable of beating item-mean baselines on rating regression**, achieving an **RMSE of 0.8350** and **MAE of 0.6164** via linear score-to-rating calibration.

The entire benchmark operates across 45+ Python modules (~4,500 SLOC), utilizing seed-pinned deterministic negative sampling (seed=42) and executing in ~7.5 GPU-hours on modern Blackwell-generation NVIDIA hardware (RTX 5070 Ti).

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Pattern & System Hierarchy
The repository is engineered around a modular, shared-foundation pattern with strict phase boundaries and decoupled execution paths:
1. **Foundation Ingestion & Feature Engineering (`src/data/`, `src/graph/`):** Two-pass streaming preprocessing designed to ingest 50 GB JSONL datasets within tight RAM budgets (<16 GB), creating 20-core filtered interactions, 384-dimensional sentence transformer embeddings, and SciPy-backed sparse adjacency matrices.
2. **Model Zoo & Computation Kernels (`src/models/`):** Implementation of 8 discrete recommender architectures with decoupled forward, inference scoring (`score_candidates`, `predict_batch`), and graph message passing routines.
3. **Evaluation & Calibration Engine (`src/evaluation/`):** A duck-typed evaluation layer supporting the uniform leave-one-out **1-vs-99 negative candidate ranking protocol** alongside least-squares ($a \cdot \text{score} + b$) rating calibration.
4. **Meta-Ensemble Stacking (`src/phase3_meta_ensemble.py`):** An out-of-fold prediction harness gathering frozen checkpoint scores across validation candidate sets to train a gradient boosted ranking tree (`LGBMRanker`).

```mermaid
graph TD
    Raw["Raw HotelRec.txt (50.3M JSONL, 50 GB)"] --> P1["Pass 1: Streaming Frequency Counter & K-Core Pruner"]
    P1 --> P2["Pass 2: Streaming Parquet Writer & Label Encoder"]
    P2 --> Split["Deterministic 80/10/10 Split (Train, Val, Test)"]
    
    Split --> SSeq["Sequential Stream (src/data/sequential.py)"]
    Split --> SGraph["Heterogeneous Graph Builder (src/graph/hetero_adj.py)"]
    Split --> SAspect["Sub-Rating Aggregator (src/data/subratings.py)"]
    Split --> SText["MiniLM Review Encoder (scripts/encode_text.py)"]
    
    SSeq --> M_SASRec["SASRec (Kang & McAuley 2018)"]
    SGraph --> M_LightGCN["LightGCN-HG (Metadata Tiers)"]
    SAspect --> M_NeuMF["NeuMF-Attn (Sub-Rating Attention)"]
    SText --> M_TextNCF["TextNCF Multi-Task (BPR + Rating MSE)"]
    
    M_SASRec --> Pred_SASRec["Val & Test Scores (SASRec)"]
    M_LightGCN --> Pred_LGCN["Val & Test Scores (LightGCN-HG)"]
    M_NeuMF --> Pred_NeuMF["Val & Test Scores (NeuMF-Attn)"]
    M_TextNCF --> Pred_TNCF["Val & Test Scores (TextNCF-MT)"]
    
    Pred_SASRec & Pred_LGCN & Pred_NeuMF & Pred_TNCF --> LGBM["Phase 3 LGBMRanker (LambdaRank Objective)"]
    LGBM --> EvalRanking["1-vs-99 Ranking Evaluation (HR@k, NDCG@k)"]
    LGBM --> EvalRating["Lstsq Calibration (RMSE, MAE)"]
```

### 2.2 Complete Technology Breakdown
- **Runtime Environment:** Python 3.11 pinned via `.python-version`; package setup via editable install (`pip install -e .`).
- **Deep Learning Framework:** PyTorch 2.2+ (CUDA 12.8 nightly build for Blackwell architecture SM_120 compatibility).
- **Tree-Based Ranking Engine:** LightGBM 4.3+ (`LGBMRanker` executing the `lambdarank` pairwise/listwise objective).
- **Text Representation Model:** `sentence-transformers` (`all-MiniLM-L6-v2`), generating fixed 384-dimensional dense semantic vectors.
- **Graph & Sparse Computation:** `scipy.sparse` (COO and CSR formats), enabling pure CPU-based graph construction without triggering GPU CUDA context overhead.
- **High-Performance Storage:** Apache Parquet via `pyarrow` and `pandas` for columnar disk storage; JSON/JSONL for raw streaming ingest.
- **Configuration & Seed Management:** PyYAML configuration drivers (`configs/*.yaml`) paired with deterministic seeding covering Python `random`, NumPy, PyTorch CPU/CUDA, and `cudnn.deterministic = True`.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 3.1 Streaming Two-Pass K-Core Ingestion
Processing the 50.3M interaction raw dataset (`HotelRec.txt`, 50 GB) without triggering Out-Of-Memory (OOM) fatal errors on a single workstation requires a streaming two-pass algorithm in [`src/data/preprocess.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/data/preprocess.py):
1. **Pass 1a (Frequency Counting):** A streaming iterator traverses the 50M lines. The JSON parser extracts only `author` and `hotel_url` strings into two `collections.Counter` objects. Text bodies, dates, and property dictionaries are discarded immediately.
2. **Pass 1b (Iterative K-Core Graph Reduction):** Adjacency dictionaries `user_items: dict[str, set[str]]` and `item_users: dict[str, set[str]]` are populated. The engine executes iterative graph pruning:
   $$\text{Prune } u \in \mathcal{U} \iff |\mathcal{I}_u| < k, \quad \text{Prune } i \in \mathcal{I} \iff |\mathcal{U}_i| < k$$
   For $k=20$, the graph stabilizes to **47,152 users**, **26,705 items**, and **1,849,578 interactions** (sparsity = 99.86%), shedding 99.78% of uninformative one-shot users.
3. **Pass 2 (Parquet Serialization & ID Mapping):** The raw file is read a second time. Rows matching the surviving `(user, item)` set are mapped to contiguous integer IDs $[0, |\mathcal{U}|-1]$ and $[0, |\mathcal{I}|-1]$. Categorical metadata, sub-ratings, and timestamps are structured into `interactions.parquet`, while mapping tables are persisted to `user2id.json` and `item2id.json`.

```
Raw Review Line (JSONL)
  │
  ├── author: "users/100..." ─────────┐
  ├── hotel_url: "Hotel_Review-..." ─┼──> Contiguous ID Mapping (user_id: 0..47151, item_id: 0..26704)
  ├── rating: 5.0                     │
  ├── date: "2016-04-12"              │
  ├── text: "Exceptional service..." ─┼──> Frozen all-MiniLM-L6-v2 (384-dim)
  └── property_dict: {                │
        "Service": 5.0, Cleanliness: 5.0...
      } ──────────────────────────────┴──> Aspect Tensor (Service, Cleanliness, Location, Value, Rooms, Sleep)
```

### 3.2 Splitting & Leakage Containment
Splitting is handled by [`src/data/split.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/data/split.py) using a global 80/10/10 train/validation/test random split pinned to `seed=42`:
- **Train Split:** 1,479,662 interactions (80%).
- **Validation Split:** 184,958 interactions (10%).
- **Test Split:** 184,958 interactions (10%).

**Strict Leakage Boundaries:**
- **Text User Profiles vs. Item Profiles:** As documented in [`src/data/text_embeddings.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/data/text_embeddings.py), user semantic profiles average MiniLM embeddings **strictly from training-split interactions**. Including validation or test reviews would leak future user sentiment into input features. Conversely, item embeddings aggregate across all splits because hotel textual descriptions represent invariant physical property metadata.
- **Item Sub-Rating Aggregation:** In [`src/models/neumf_attn.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/neumf_attn.py), hotel sub-rating averages across the 6 aspects are computed exclusively over the training split, with missing entries imputed via training-set global column means.

### 3.3 Evaluation Protocol: 1-vs-99 Leave-One-Out
To ensure absolute parity with established recommender system literature (He et al., 2017), the evaluation framework in [`src/evaluation/ranking.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/evaluation/ranking.py) constructs an evaluation candidate pool:
1. For every test interaction $(u, i^+)$, 99 negative items $\{i_1^-, \dots, i_{99}^-\}$ are sampled uniformly from the catalog such that $i_j^- \notin \mathcal{I}_u$ (user never interacted with $i_j^-$ across train, val, or test).
2. The model predicts scores for all 100 candidates: $\mathbf{s} = [s(u, i^+), s(u, i_1^-), \dots, s(u, i_{99}^-)]$.
3. The array is ranked in descending order using `torch.sort(descending=True)`.
4. Rank metrics are calculated for $K \in \{5, 10, 20\}$:
   $$\text{HR}@K = \mathbb{I}(\text{rank}(i^+) \le K)$$
   $$\text{NDCG}@K = \frac{\mathbb{I}(\text{rank}(i^+) \le K)}{\log_2(\text{rank}(i^+) + 1)}$$

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 SASRec: Self-Attentive Sequential Recommendation
Implemented in [`src/models/sasrec.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/sasrec.py), SASRec captures fine-grained sequential dynamics by modeling users' time-ordered review trajectories.
- **Sequence Preprocessing & ID Shifting:** Item IDs are shifted by $+1$, reserving index $0$ exclusively as the causal padding token. Sequences are left-padded up to `max_seqlen = 100`.
- **Causal Transformer Architecture:**
  - Token Embedding: $\mathbf{E}_I \in \mathbb{R}^{(|\mathcal{I}|+1) \times d}$ ($d=128$).
  - Learnable Position Embedding: $\mathbf{E}_P \in \mathbb{R}^{L \times d}$ ($L=100$).
  - Sequence Representation: $\mathbf{H}_0 = (\mathbf{E}_{I, s} + \mathbf{E}_P) \odot \text{Dropout}(p=0.2)$.
  - Multi-Head Attention: 2 layers, 2 heads per layer, with GELU feed-forward networks, pre-layer normalization (`norm_first=True`), and an upper-triangular causal attention mask:
    $$\mathbf{M}_{ij} = \begin{cases} 0 & i \ge j \\ -\infty & i < j \end{cases}$$
- **Scoring & Loss:** At inference, the final unpadded hidden state $\mathbf{h}_L \in \mathbb{R}^d$ acts as the dynamic user preference vector. Scoring against candidate embeddings $\mathbf{e}_c$ is a batched dot-product:
  $$\hat{y}_{u, c} = \mathbf{h}_{u, L}^\top \mathbf{e}_c$$
  Training minimizes the pairwise Bayesian Personalized Ranking (BPR) loss:
  $$\mathcal{L}_{\text{BPR}} = - \sum_{(u, i^+, i^-)} \ln \sigma(\hat{y}_{u, i^+} - \hat{y}_{u, i^-})$$

```
Input Sequence: [0, 0, ..., item_42, item_108, item_7]
                       │          │         │
                   ┌───▼──────────▼─────────▼───┐
                   │    Token + Position Emb    │
                   └───┬────────────────────────┘
                       ▼
                   ┌────────────────────────────┐
                   │ Causal Transformer (L=2)   │ <── Causal Mask
                   └───┬────────────────────────┘
                       ▼
               Last Hidden State h_u (dim=128)
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
Positive Item e_pos             99 Negative Items e_neg
  s_pos = h_u · e_pos             s_neg = h_u · e_neg
       └───────────────┬───────────────┘
                       ▼
               Top-K Rank Ordering
```

### 4.2 LightGCN-HG: Heterogeneous Graph Convolution with Geographic Pivots
Implemented in [`src/models/lightgcn_hg.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/lightgcn_hg.py) and [`src/graph/hetero_adj.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/graph/hetero_adj.py), LightGCN-HG addresses graph sparsity by introducing geographic taxonomy pivot nodes.
- **Node Partitioning:** The global node space $\mathcal{V}$ ($N = 86,110$) concatenates five contiguous partitions:
  $$\mathcal{V} = [\mathcal{U} \,(47,152) \mid \mathcal{I} \,(26,705) \mid \mathcal{G}_{\text{city}} \,(10,503) \mid \mathcal{G}_{\text{region}} \,(1,586) \mid \mathcal{G}_{\text{country}} \,(164)]$$
- **Symmetric Normalized Heterogeneous Adjacency:** Edges connect users to hotels (bipartite interactions) and hotels to geographic pivots (metadata affiliations). The normalized adjacency matrix $\hat{\mathbf{A}} \in \mathbb{R}^{N \times N}$ is formulated as:
  $$\hat{\mathbf{A}} = \mathbf{D}^{-\frac{1}{2}} \mathbf{A} \mathbf{D}^{-\frac{1}{2}}, \quad \mathbf{D}_{ii} = \sum_j \mathbf{A}_{ij}$$
  Constructed via SciPy sparse COO arrays with zero PyTorch runtime dependencies.
- **Graph Convolution & Representation Slicing:** Embeddings propagate linearly without non-linearities:
  $$\mathbf{E}^{(k)} = \hat{\mathbf{A}} \mathbf{E}^{(k-1)}, \quad \mathbf{E}^* = \frac{1}{K+1}\sum_{k=0}^K \mathbf{E}^{(k)}$$
  Scoring exclusively slices the user and item partitions: $\mathbf{e}_u^* = \mathbf{E}^*[u]$, $\mathbf{e}_i^* = \mathbf{E}^*[|\mathcal{U}| + i]$. Pivot nodes exchange neighborhood signals between geographically adjacent hotels without directly participating in scoring.

### 4.3 NeuMF-Attn: Neural Matrix Factorization with Aspect-Level Attention
Implemented in [`src/models/neumf_attn.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/neumf_attn.py), this model augments He et al.'s NeuMF with dynamic per-user attention across six sub-rating dimensions:
$$\mathcal{A} = \{\text{Service}, \text{Cleanliness}, \text{Location}, \text{Value}, \text{Rooms}, \text{Sleep Quality}\}$$
- **Dual-Branch Collaborative Backbone:**
  - Generalized Matrix Factorization (GMF): $\mathbf{\phi}^{\text{GMF}} = \mathbf{p}_u^G \odot \mathbf{q}_i^G \in \mathbb{R}^{64}$.
  - Multi-Layer Perceptron (MLP): $\mathbf{\phi}^{\text{MLP}} = \text{MLP}([\mathbf{p}_u^M \parallel \mathbf{q}_i^M])$, with layer sizes $[128 \to 256 \to 128 \to 64]$, ReLU activations, and $p=0.2$ dropout.
- **Per-User Aspect Attention Mechanism:**
  User GMF vectors are projected into aspect preference scores:
  $$\mathbf{\alpha}_u = \text{Softmax}(\mathbf{W}_{\text{attn}} \mathbf{p}_u^G + \mathbf{b}_{\text{attn}}) \in \mathbb{R}^6$$
  The scalar property quality score is computed via the inner product of the user's aspect weights and the hotel's pre-aggregated aspect ratings $\mathbf{a}_i \in \mathbb{R}^6$:
  $$q(u, i) = \mathbf{\alpha}_u^\top \mathbf{a}_i$$
- **Final Prediction:**
  $$\hat{y}_{ui} = \sigma\left(\mathbf{h}^\top [\mathbf{\phi}^{\text{GMF}} \parallel \mathbf{\phi}^{\text{MLP}} \parallel q(u, i)]\right)$$

### 4.4 TextNCF Family: Multimodal Dense Semantic Encodings
Implemented in [`src/models/text_ncf.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/text_ncf.py) and [`src/models/text_ncf_mt.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/models/text_ncf_mt.py):
- **Frozen Dense Feature Buffers:** Review texts are encoded offline using `all-MiniLM-L6-v2` into 384-dimensional dense vectors. User representations $\mathbf{t}_u \in \mathbb{R}^{384}$ are formed by mean-pooling review embeddings over the training set; item representations $\mathbf{t}_i \in \mathbb{R}^{384}$ are mean-pooled across all reviews. These are registered as PyTorch device buffers.
- **Linear Projection & Interaction:**
  $$\mathbf{\psi}_u = \mathbf{W}_u \mathbf{t}_u, \quad \mathbf{\psi}_i = \mathbf{W}_i \mathbf{t}_i \quad (\mathbb{R}^{384} \to \mathbb{R}^{64})$$
  $$\mathbf{\phi}^{\text{Text}} = \mathbf{\psi}_u \odot \mathbf{\psi}_i$$
- **Multi-Task Objective (TextNCF-MT):** To prevent dense text features from distorting collaborative signals, the model branches into dual heads: a ranking head ($s_{\text{rank}}$) and an explicit rating head ($\hat{r}_{ui}$). The network is trained with a composite loss ($\alpha = 0.7$):
  $$\mathcal{L}_{\text{total}} = \alpha \mathcal{L}_{\text{BPR}}(s_{\text{rank}}^+, s_{\text{rank}}^-) + (1-\alpha) \frac{1}{|\mathcal{B}|}\sum_{(u,i) \in \mathcal{B}} (\hat{r}_{ui} - r_{ui})^2$$

### 4.5 Phase 3 Stacking Engine: LightGBM LambdaRank
Implemented in [`src/phase3_meta_ensemble.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/phase3_meta_ensemble.py):
- **Out-of-Fold Score Extraction:** Frozen checkpoints of the four headline variants—SASRec, LightGCN-HG, NeuMF-Attn, and TextNCF Multi-Task—score all 100 validation candidates for all users.
- **Per-User Min-Max Normalization:** For each user group $g$, raw model output vectors $\mathbf{s}_g$ are mapped to unit intervals:
  $$\tilde{\mathbf{s}}_{g, m} = \frac{\mathbf{s}_{g, m} - \min(\mathbf{s}_{g, m})}{\max(\mathbf{s}_{g, m}) - \min(\mathbf{s}_{g, m}) + \epsilon}$$
- **Tree-Based Listwise Ranking:** An `LGBMRanker` is trained on normalized features with `objective="lambdarank"`, `ndcg_eval_at=[5, 10, 20]`, `learning_rate=0.05`, and `n_estimators=300`.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Dataset Specifications & Preprocessing Statistics
The raw dataset and subsequent 20-core reduction exhibit the following parameters recorded in [`results/data_evaluation.json`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/results/data_evaluation.json):

| Metric / Parameter | Raw HotelRec Dataset | Filtered 20-Core Subset |
|---|---|---|
| **Total Interactions** | 50,264,531 | 1,849,578 |
| **Unique Users ($\|\mathcal{U}\|$)** | 21,891,404 | 47,152 |
| **Unique Items ($\|\mathcal{I}\|$)** | 365,057 | 26,705 |
| **Graph Density / Sparsity** | 0.00063% / 99.99937% | 0.144% / 99.856% |
| **Mean User Review Count** | 2.30 (Median: 1.0) | 39.22 (Min: 20, Max: 1,193,017) |
| **Mean Item Review Count** | 137.69 (Median: 41.0) | 69.26 (Min: 20) |
| **Users with 1 Review** | 14,787,425 (67.55%) | 0 (Pruned by k-core) |
| **Overall Rating Distribution** | Mean: 4.15, Std: 1.12 | Mean: 4.08, Std: 1.08 |
| **5-Star / 4-Star Reviews** | 26.1M (51.9%) / 13.4M (26.7%) | 78.4% combined $\ge 4.0$ stars |
| **Review Text Length** | 127.03 words (Std: 130.69) | 100% text coverage |

### 5.2 Top-K Ranking Benchmark Results (1-vs-99 Test Protocol)
Evaluated across 184,958 test users using 1 positive item and 99 randomly sampled negatives:

| Architecture | Variant / Owner | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 |
|---|---|---|---|---|---|---|---|
| **Popularity** | Baseline | 0.3150 | 0.4215 | 0.5538 | 0.2318 | 0.2662 | 0.2995 |
| **GMF** ($d=64$) | Neural Baseline | 0.5553 | 0.6685 | 0.7936 | 0.4498 | 0.4863 | 0.5179 |
| **ItemKNN** ($K=20$) | Baseline | 0.6835 | 0.6870 | 0.7091 | 0.6082 | 0.6093 | 0.6150 |
| **Vanilla TextNCF** | Variant C (Base) | 0.5688 | 0.6787 | 0.7951 | 0.4702 | 0.5057 | 0.5351 |
| **TextNCF Multi-Task** | Variant C (Enhanced) | 0.5742 | 0.6864 | 0.8031 | 0.4734 | 0.5097 | 0.5392 |
| **Vanilla NeuMF** | Variant B (Ablation) | 0.5978 | 0.7254 | 0.8468 | 0.4815 | 0.5228 | 0.5536 |
| **NeuMF-Attn** | Variant B (Enhanced) | 0.5970 | 0.7245 | 0.8465 | 0.4809 | 0.5221 | 0.5530 |
| **Vanilla LightGCN** ($L=1, d=256$) | Hriday (Bipartite) | 0.6414 | 0.7532 | 0.8612 | 0.5315 | 0.5677 | 0.5950 |
| **LightGCN-HG** ($L=1, d=256$) | Hriday (Geo Tiers) | 0.6460 | 0.7591 | 0.8655 | 0.5352 | 0.5718 | 0.5988 |
| **Phase 3 LGBMRanker** | Stacking Ensemble | 0.6600 | 0.7739 | 0.8782 | 0.5474 | 0.5843 | 0.6107 |
| **SASRec** ($L=2, d=128$) | **Hriday (Primary)** | **0.8502** | **0.8808** | **0.9173** | **0.8294** | **0.8392** | **0.8484** |

### 5.3 Rating Prediction Calibration Benchmark (Test Split)
Evaluated across 184,958 interactions using ordinary least squares calibration ($\hat{r} = a \cdot \text{score} + b$) fitted on validation predictions:

| Model | Calibration Slope $a$ | Intercept $b$ | RMSE (Calibrated) | MAE (Calibrated) |
|---|---|---|---|---|
| **GlobalMean** (Sanity) | — | 4.0822 | 0.9315 | 0.7048 |
| **ItemKNN** ($K=20$) | — | — | 0.9590 | 0.7094 |
| **GMF** | $\approx 0.0000$ | $\approx 4.0800$ | 0.9302 | 0.7002 |
| **Vanilla LightGCN** | 0.0008 | 4.0658 | 0.9312 | 0.7025 |
| **LightGCN-HG** | 0.0009 | 4.0655 | 0.9312 | 0.7025 |
| **TextNCF Multi-Task** | 0.0128 | 4.1008 | 0.9304 | 0.7035 |
| **NeuMF-Attn** | 0.0208 | 4.0526 | 0.9304 | 0.7032 |
| **SASRec** | $\approx 0.0000$ | $\approx 4.0800$ | 0.9315 | 0.7048 |
| **Popularity** (Item Mean) | — | — | 0.8685 | 0.6749 |
| **Phase 3 LGBMRanker** | **0.0261** | **4.0455** | **0.8350** | **0.6164** |

### 5.4 Compute Resource Allocation & Runtime Telemetry
Benchmarked on an Intel Core i9 / NVIDIA GeForce RTX 5070 Ti platform:
- **Two-Pass Preprocessing:** 25.4 minutes (Pass 1: ~14 min, Pass 2: ~11 min; RAM peak: 11.2 GB).
- **Text Embedding Ingestion:** 11.1 minutes for 1.85M reviews via MiniLM batch inference (`batch_size=512`, FP16).
- **SASRec Training:** 869.39 seconds (~14.5 min) across 15 epochs (best val at epoch 15).
- **LightGCN-HG Training:** 3,160.23 seconds (~52.7 min) across 37 epochs (256-dim embeddings, 86,110 nodes).
- **NeuMF-Attn Training:** 5,761.39 seconds (~96.0 min) across 50 epochs (GMF 64, MLP 64, Aspect attention).
- **Vanilla NeuMF Training:** 6,939.71 seconds (~115.7 min) across 50 epochs.
- **Phase 3 Stacking Pipeline:** ~2.1 minutes total (~70 s inference scoring across 4 models + 50 s LightGBM training).
- **Cumulative End-to-End Benchmark Compute:** $\approx 7.5$ GPU-hours.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 The Strong-Model Dilution Effect in Stacking
A primary architectural finding emerged from Phase 3 integration: **stacking diverse models can degrade ranking performance when one single model dramatically outperforms all competitors**.
- **Root Cause Analysis:** SASRec achieved HR@10 = 0.8808, exceeding LightGCN-HG (0.7591) by 12.1 percentage points and TextNCF-MT (0.6864) by 19.4 percentage points. However, the Phase 3 ensemble attained only HR@10 = 0.7739. Inspection of LightGBM split-gain feature importances ([`results/phase3_meta/feature_importances.json`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/results/phase3_meta/feature_importances.json)) revealed the underlying pathology:
  - `text_ncf_mt`: **2,582**
  - `neumf_attn`: **2,419**
  - `lightgcn_hg`: **2,345**
  - `sasrec`: **1,654**
- SASRec was the *least utilized* feature by the tree booster. Because per-user min-max normalization squashed all candidate score distributions to $[0, 1]$, the decision trees lost the absolute margin of certainty separating SASRec's positive recommendations from its negatives. LightGBM treated all four models as democratically equal information channels, diluting SASRec's clean signal with noise from the weaker collaborative and textual variants.
- **Production Countermeasure:** In production re-ranking pipelines where sequential models exhibit extreme dominance, stacking must incorporate raw logits alongside localized z-scores ($z = (s - \mu_u) / \sigma_u$), or adopt a cascade architecture where SASRec provides top-50 candidate retrieval before meta-features re-rank the tail.

```
Individual SASRec Logits:
Positive Item: +14.2 ──────────────────────────┐
Negative Items: -3.1, -4.5, -2.8 ...           ├──> Clear Margin (Confidence Preserved)
                                               │
Per-User Min-Max Normalization:                ▼
Positive Item: 1.000 ──────────────────────────┐
Negative Items: 0.12, 0.08, 0.15 ...           ├──> Strips Absolute Confidence Scale
                                               │
LightGBM Split-Gain Consequence:               ▼
Equalizes Feature Variance across Modalities ───> SASRec Down-Weighted (1654 vs 2582)
                                               │
Outcome: Ranking Dilution (0.8808 -> 0.7739) ──┴──> Calibration Advantage (RMSE: 0.8350)
```

### 6.2 Ranking vs. Rating Invariance: The Calibration Dichotomy
Another critical trade-off centers on BPR loss optimization. While BPR perfectly optimizes the pairwise Area Under the ROC Curve (AUC) for ranking, its outputs are uncalibrated unbounded logits with near-zero correlation to explicit star ratings.
- Across all pure BPR neural models (GMF, SASRec, LightGCN), linear calibration against true star ratings resulted in slopes of $a \approx 0.0000$ and intercepts collapsing to the global mean $b \approx 4.08$. This caused all neural rankers to produce RMSE $\approx 0.9315$, performing significantly worse than a naive item-mean popularity baseline (RMSE = 0.8685).
- **The Phase 3 Resolution:** The LightGBM LambdaRank ensemble was the only architecture capable of overcoming this limitation. By building non-linear tree splits across the four heterogeneous scoring spaces, LightGBM generated a graded composite score distribution across positive items. The calibration slope surged by a factor of 30 ($a = 0.0261$), driving test RMSE down to **0.8350**—beating Popularity, ItemKNN, and all deep learning baselines.

### 6.3 Graph Ingestion Memory Footprint & Windows Subsystem Constraints
During initial experiments, assembling the heterogeneous graph using PyTorch Geometric or eager `torch.sparse` allocations inside Jupyter notebooks triggered persistent CUDA out-of-memory errors and kernel DLL locking when concurrent processes accessed the GPU.
- **System Countermeasure:** The graph build pipeline was isolated into [`src/graph/hetero_adj.py`](file:///c:/Users/hifia/Projects/SJSU_SPRING_2026/RecSysProject/src/graph/hetero_adj.py) using pure SciPy sparse operations. By keeping node indexing, coordinate list construction, and degree normalization purely in system RAM as NumPy arrays, graph construction executes in under 45 seconds, requiring PyTorch sparse tensor conversions only during model parameter initialization inside dedicated training workers.
