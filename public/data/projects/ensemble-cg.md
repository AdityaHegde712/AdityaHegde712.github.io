# Ensemble-CG: Empirical Investigation into the Compositional Generalization Bounds of Ensemble Learning Architectures

## 1. Executive Summary & Problem Framing

### 1.1 The Core Scientific Problem
Modern machine learning models demonstrate impressive capacity for in-distribution (IID) interpolation, yet frequently exhibit catastrophic performance degradation when confronted with **compositional generalization (CG)** tasks. Compositional generalization is formally defined as the capacity of an inductive learner to correctly interpret, bind, and execute novel, systematically withheld combinations of constituent primitives that were observed extensively in isolation during training. While neural sequence-to-sequence networks, recurrent neural networks (RNNs), and transformers have undergone exhaustive scrutiny regarding systematicity failures on syntactic and semantic benchmarks (e.g., Lake & Baroni, 2018; Hupkes et al., 2020; Keysers et al., 2020), classical non-neural ensemble methods have largely existed outside this evaluative paradigm.

Ensemble architectures—specifically Random Forests (Breiman, 2001), Bagging (Breiman, 1996), AdaBoost (Freund & Schapire, 1997), Gradient Boosted Decision Trees (Friedman, 2001), XGBoost (Chen & Guestrin, 2016), Soft Voting Classifiers, and Multi-Tier Stacking Meta-Learners—represent the definitive industry gold standard for structured tabular, decision-support, and metric-critical regression/classification domains. Despite their universal deployment, a fundamental theoretical and empirical question remained unanswered: **Do classical ensemble learning algorithms possess inherent architectural or algorithmic inductive biases that promote, inhibit, or alter compositional generalization?**

```
                     ┌─────────────────────────────────────────────────────────────┐
                     │          The Induction Paradigm Dilemma in Ensembles        │
                     └──────────────────────────────┬──────────────────────────────┘
                                                    │
             ┌──────────────────────────────────────┴──────────────────────────────────────┐
             ▼                                      ▼                                      ▼
   [ Diversity Hypothesis ]            [ Memorization Hypothesis ]                 [ Null Hypothesis ]
Combining diverse sub-learners          Sequential boosting & bagging          Ensembling shifts IID decision
patches fragmented sub-spaces,         over-indexes on training pairs,          boundaries but leaves axis-
recovering cross-domain composition   amplifying failure on unseen targets    aligned partition limits intact
```

Three competing theoretical hypotheses govern this inquiry:
1. **The Diversity Hypothesis:** If individual base learners capture orthogonal, partial primitive subspaces of the underlying grammar or function space, ensembling mechanisms (such as majority voting, bagging, or soft-probability averaging) might synthesize these disjoint primitives into a coherent composite representation, effectively improving out-of-distribution compositional generalization beyond that of any solitary estimator.
2. **The Memorization Amplification Hypothesis:** Boosting and bagging routines minimize empirical risk via variance and bias reduction over the specific observed Joint Distribution $\mathcal{D}_{\text{train}}(x, y)$. In doing so, iterative residual fitting (AdaBoost, Gradient Boosting) forces the ensemble to tightly over-index on the exact co-occurrences and joint correlations of primitives observed in training, severely magnifying generalization penalties on out-of-distribution composite pairs.
3. **The Null Hypothesis:** Ensembling shifts raw IID test accuracy by smoothing decision margins, but has no measurable structural effect on the underlying compositional generalization gap. Because decision tree partitions are restricted to orthogonal, axis-aligned hyperplanes in the feature space, ensembling simply averages step functions without synthesizing algebraic rules.

### 1.2 Engineering & Scientific Objectives
The `Ensemble-CG` research program was initiated to mathematically formulate, build, execute, diagnose, and rigorously benchmark these hypotheses across synthetic and established NLP benchmarks. The primary objectives executed in this codebase include:
- **Pre-Registered Hypothesis Evaluation:** Formal statistical testing of four core hypotheses:
  - **H1 (Main Aggregation Effect):** Ensemble learners exhibit a significantly wider IID-to-compositional accuracy gap ($\Delta_{\text{CG}} = \text{Metric}_{\text{IID}} - \text{Metric}_{\text{CG}}$) than a capacity-matched single decision tree baseline.
  - **H2 (Diversity Correlation):** Base learner disagreement diversity negatively correlates with the compositional generalization gap (i.e., higher diversity yields superior compositional transfer).
  - **H3 (Boosting vs. Bagging Aggregation Disparity):** Sequentially boosted learners exhibit substantially greater compositional degradation than parallel bagged learners due to residual error over-indexing.
  - **H4 (Cross-Task Structural Concordance):** Relative algorithmic rankings of compositional vulnerability are invariant across structural task formulations (synthetic multi-class arithmetic vs. linguistic sequence-to-action semantic parsing).
- **Addressing Critical Methodological Flaws:** Identification and remediation of critical structural pitfalls present in standard benchmark splits, including the mathematical collapse of accuracy under total class omission (Variant A vs. Variant B splits) and statistical power collapse in nonparametric hypothesis tests.
- **Root-Cause Mechanistic Isolation:** Deep ablation isolating the mathematical mechanisms behind ensemble failure modes, ranging from tree depth capacity mismatches to feature subsampling pathologies under high-dimensional sparse ngram vocabularies.

### 1.3 Intended Evaluators, Environments, and Production Scope
The codebase is designed as an open-source, CPU-tractable, statistically fortified experimental testbed. It operates without high-performance GPU dependencies, running deterministic multi-seed replications on standard workstation CPUs (Intel/AMD multi-core architectures) via optimized, parallelized scikit-learn and XGBoost pipelines. The system targets ML research scientists, benchmark authors, and staff algorithms architects evaluating risk boundaries when deploying tree-based ensembles into environments governed by non-stationary, compositional distribution shift.

---

## 2. Architecture & Technical Stack

### 2.1 Architectural Paradigm
The project adopts a modular, reproducible empirical architecture separating data synthesis, feature vectorization, model zoo orchestration, statistical inferencing, and error diagnostics.

```
c:\Users\hifia\Projects\Annie
├── data/                                 # Ground-truth benchmark corpora
│   ├── simple_split/                     # SCAN official IID split
│   │   ├── tasks_train_simple.txt        # 16,728 samples
│   │   └── tasks_test_simple.txt         # 4,182 samples
│   └── add_prim_split/                   # SCAN official compositional split
│       ├── tasks_train_addprim_jump.txt  # 14,670 samples
│       └── tasks_test_addprim_jump.txt   # 7,706 samples
├── src/                                  # Production modules & shared libraries
│   ├── encoding.py                       # PositionalLabelEncoder & sequence padder
│   ├── features.py                       # Strict train-split CountVectorizer pipeline
│   ├── models.py                         # Zoo of 8 primary classifiers + ablations
│   ├── metrics.py                        # Exact match, token accuracy, F1 scores
│   └── statistics.py                     # Bootstrap CI, paired Wilcoxon, Holm-Bonferroni, Cliff's delta
├── experiment1/                          # Experiment 1: Synthetic Arithmetic & Ablations
│   ├── data.py                           # Primitive arithmetic generator (Variant A & B)
│   ├── features.py                       # Derived feature extractor (diff, ratio, sign)
│   ├── models.py                         # Local model zoo configurations
│   ├── metrics.py                        # Nearest Primitive Score implementation
│   ├── stats.py                          # Multi-seed inferential statistics
│   ├── run.py                            # End-to-end execution runner
│   ├── adaboost_capacity_check.py        # Depth-3 vs Depth-6 capacity ablation
│   ├── h3_boosting_vs_bagging.py         # Group-level paired Wilcoxon evaluation
│   ├── feature_sensitivity.py            # Feature ablation (with vs without derived features)
│   ├── error_analysis.py                 # Near-miss & reversed-order error profiler
│   ├── experiment4_diversity.py          # Random Forest n_estimators × max_features sweep
│   └── experiment4_plots.py              # Visual generation for diversity curves
├── experiments/                          # Experiment runners
│   └── experiment_2.py                   # SCAN multi-output classification runner
├── results/                              # Durable empirical artifacts
│   ├── experiment_2/                     # SCAN empirical records
│   │   ├── raw/                          # Per-seed execution CSVs
│   │   ├── predictions/                  # Binary compressed npz arrays of outputs
│   │   └── summaries/                    # Evaluated exact-match, F1, & Wilcoxon tables
│   ├── experiment1_variant_a_summary.csv # Empirical logs for Variant A
│   ├── experiment1_variant_b_summary.csv # Empirical logs for Variant B (Headline)
│   ├── experiment1_adaboost_capacity_summary.csv
│   ├── experiment1_h3_boosting_vs_bagging.csv
│   ├── experiment1_error_analysis_summary.csv
│   ├── experiment4_diversity_results.csv
│   └── h4_cross_experiment_ranking.csv
└── requirements.txt                      # Pinned Python package dependencies
```

### 2.2 System & Software Stack
The execution platform utilizes a zero-cost, fully pinned Python ecosystem:
- **Language Runtime:** Python 3.10+ / 3.13 (x86_64, Windows Subsystem and Native Windows PowerShell execution environments).
- **Core ML & Ensembling:** `scikit-learn` (v1.3.0+), providing `DecisionTreeClassifier`, `RandomForestClassifier`, `BaggingClassifier`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `VotingClassifier`, `StackingClassifier`, `MultiOutputClassifier`, and `CountVectorizer`.
- **Gradient Boosted Trees:** `xgboost` (v1.7.0+), supporting regularized multi-class tree boosting via histogram-optimized split-finding algorithms and `mlogloss` objective metrics.
- **Scientific Computing & Vector Algebra:** `numpy` (v1.24.0+), `scipy` (v1.11.0+, leveraging `scipy.stats.wilcoxon`, `scipy.stats.spearmanr`, and `scipy.stats.kendalltau`), `pandas` (v2.0.0+).
- **Multiple Comparisons & Inferential Statistics:** `statsmodels` (v0.14.0+), delivering Family-Wise Error Rate (FWER) controls via `statsmodels.stats.multitest.multipletests`.
- **Data Serialization & Formats:** Compressed binary NumPy arrays (`.npz`) for multi-label prediction matrices; standard RFC-4180 CSV formats for metrics and error catalogs.

### 2.3 Comprehensive Model Zoo Specification
To ensure experimental validity, base learners across all ensemble families are rigorously standardized. The 8 canonical estimators under study are:

| Model Identifier | Ensemble Family | Internal Base Learner Architecture | Ensembling / Aggregation Hyperparameters |
|---|---|---|---|
| **DecisionTree** (Baseline) | Single Base Estimator | Cart Decision Tree (`max_depth=6`, criterion='gini') | Single tree baseline, unpruned to depth 6, `random_state=seed` |
| **RandomForest** | Bagging (Subspace Bootstrap) | Decision Tree (`max_depth=6`) | $N=200$ trees, bootstrap sampling with replacement, `max_features='sqrt'` |
| **RandomForest_maxfeat_all** | Bagging (Full Subspace Control) | Decision Tree (`max_depth=6`) | $N=200$ trees, bootstrap sampling with replacement, `max_features=None` (100% features available per split) |
| **Bagging** | Bagging (Standard Bootstrap) | Decision Tree (`max_depth=6`) | $N=200$ base trees, 100% sample bagging with replacement, full feature access (`max_features=1.0`) |
| **AdaBoost** (Primary) | Sequential Adaptive Boosting | Decision Tree (`max_depth=3`, SAMME.R real-valued) | $N=200$ estimators, learning rate $\eta=1.0$, exponential loss weight updates |
| **AdaBoost_depth6** (Diagnostic) | Sequential Adaptive Boosting | Decision Tree (`max_depth=6`, Capacity-Matched) | $N=200$ estimators, matched to baseline tree depth, learning rate $\eta=1.0$ |
| **GradientBoosting** | Additive Stage-Wise Gradient Descent | Decision Tree (`max_depth=3`) | $N=200$ estimators, deviance / log-loss criterion, learning rate $\eta=0.1$, subsample=1.0 |
| **XGBoost** | Regularized Second-Order Gradient Boosting | Exact Greedy Decision Trees (`max_depth=3`) | $N=200$ estimators, learning rate $\eta=0.1$, objective `multi:softprob`, L2 regularization ($\lambda=1.0$) |
| **Voting** | Heterogeneous Parallel Ensemble | DecisionTree (`depth=6`) + RandomForest ($N=100, \text{depth}=6$) + LogisticRegression | Soft-voting (argmax over sum of predicted probabilities); Logistic Regression scaled via standard pipeline |
| **Stacking** | Multi-Tier Meta-Learner | Base: DT (`depth=6`) + RF ($N=100, \text{depth}=6$); Meta: LogisticRegression | Out-of-fold internal 5-fold cross-validation generating base probability vectors fed to L2-regularized logistic meta-classifier |

---

## 3. End-to-End Execution Pipeline & Data Flow

The project's execution flows across two structural pipelines: the **Synthetic Compositional Arithmetic Pipeline (Experiment 1 & Experiment 4)** and the **Linguistic Semantic Sequence Parsing Pipeline (Experiment 2 - SCAN)**.

```
===================================================================================================
                       EXPERIMENT 1: SYNTHETIC ARITHMETIC DATA FLOW
===================================================================================================
  [ 5 Primitives ] ──────> [ All 20 Permutations ] ──────> [ Split Partitioning ]
  add5, mul2, neg,           (f1, f2) where f1 != f2         ├── Variant A: 4 pairs withheld
  sq, inc                                                    └── Variant B: Region withheld (x < 0)
                                                                       │
                                                                       ▼
  [ Model Predictions ] <── [ Feature Engineering ] <──────── [ Numerical Evaluation ]
  Decoded Pair Labels        x, y, diff, ratio, sign_y         y = f2(f1(x)) for x in [-50, 50]
           │
           ▼
  [ Inferential Evaluation ] ───> Paired Wilcoxon Tests (Holm-corrected), Nearest Primitive Score,
                                  Reversed-Order Diagnostic Metrics, Diversity vs Gap Correlations

===================================================================================================
                       EXPERIMENT 2: SCAN LINGUISTIC PARSING DATA FLOW
===================================================================================================
  [ SCAN Commands ] ───> [ Strict Train CountVectorizer ] ───> [ Tabular Feature Space ]
  "jump twice and walk"   Fit ONLY on Train split, max 2000    X in R^{N x D}, n-grams (1, 2)
                                                                       │
                                                                       ▼
  [ Model Predictions ] <── [ MultiOutputClassifier Wrapper ] <─ [ Action Target Vectors ]
  Action Sets / Sequences     Wraps each of the 8 models        MultiLabelBinarizer / PositionalEncoder
           │
           ▼
  [ Statistical Analysis ] ───> Exact Match & F1 Gaps, Wilcoxon vs DecisionTree,
                                Feature Subsampling Diagnosis (max_features='sqrt' vs None)
```

### 3.1 Experiment 1: Synthetic Arithmetic Pipeline
1. **Primitive Generation:** Five deterministic integer functions are established:
   $$\text{add5}(x) = x + 5, \quad \text{mul2}(x) = 2x, \quad \text{neg}(x) = -x, \quad \text{sq}(x) = \min(x^2, 10000), \quad \text{inc}(x) = x + 1$$
   The full permutation space yields $5 \times 4 = 20$ ordered pairs: $\mathcal{P} = \{(f_1, f_2) \mid f_1, f_2 \in \text{Primitives}, f_1 \neq f_2\}$.
2. **Evaluation & Ground Truth Composition:** For a sampled scalar $x \in [-50, 50]$, the label corresponds to the composite identity $y = f_2(f_1(x))$, producing string classes of the form `"add5_mul2"`.
3. **Partitioning Strategies:**
   - **Variant A (Held-Out Class Split):** A deterministic pseudo-random seed reserves $N_{\text{held}} = 4$ pairs exclusively for testing ($\mathcal{P}_{\text{test}}$), while $N_{\text{seen}} = 16$ pairs form $\mathcal{P}_{\text{train}}$. Sample counts: $300 \text{ samples/pair}$ in train ($4,800$ total), $60 \text{ samples/pair}$ in IID test ($960$ total), and $60 \text{ samples/pair}$ in compositional test ($240$ total).
   - **Variant B (Disjoint Input Region Split - Robustness Headline):** All 20 classes are populated in the training split ($300 \text{ samples/class}$, $6,000$ total). For 16 background classes, $x \sim \mathcal{U}[-50, 50]$. For the 4 target classes, training observations are restricted to the negative domain $x \in [-50, -1]$. The IID test set evaluates seen regions ($60 \text{ samples/class}$, $1,200$ total), whereas the compositional test set exclusively samples the 4 target classes from the non-overlapping positive domain $x \in [0, 49]$ ($240$ total).
4. **Feature Expansion:**
   - Raw features: $x, y$.
   - Derived features: $\Delta = y - x$, ratio $R = y / x$ (guarded with $0$ replacement on $x=0$), and $\text{sign}(y) \in \{-1, 0, 1\}$.
5. **Class Encoding & Pipeline Invariance:** Labels are mapped through `LabelEncoder` to integers $0 \dots 19$ for compatibility with XGBoost, and dynamically inverted post-prediction prior to scoring.

### 3.2 Experiment 2: SCAN Linguistic Command-to-Action Pipeline
1. **Raw Command Ingestion:** Ingests official Lake & Baroni SCAN partitions:
   - `simple_split`: Train ($16,728$ pairs), Test ($4,182$ pairs) representing uniform IID distribution.
   - `add_prim_split` (`addprim_jump`): Train ($14,670$ pairs), Test ($7,706$ pairs) where the primitive `"jump"` appears solely in trivial isolation (`"jump"` $\to$ `I_JUMP`) during training, while test sequences evaluate all complex compositions (e.g., `"jump twice after walk"`, `"turn right and jump thrice"`).
2. **Feature Extraction with Zero-Leakage Boundaries:** `CountVectorizer` is parameterized with $n$-gram range $(1, 2)$, token extraction pattern `r"[^\s]+"`, and capped at $2,000$ maximum features. Crucially, the vectorizer is fitted **strictly on the training split** of the corresponding condition, eliminating compositional vocabulary leakage.
3. **Target Binarization vs. Positional Encodings:**
   - **Multi-Label Set Prediction:** Evaluated via `MultiLabelBinarizer` across the 6-token primitive alphabet: `{'I_JUMP', 'I_LOOK', 'I_RUN', 'I_TURN_LEFT', 'I_TURN_RIGHT', 'I_WALK'}`.
   - **Padded Positional Sequence Prediction:** Encodes variable-length action sequences up to $\text{MAX\_OUTPUT\_LENGTH} = 48$. Output sequences are tokenized, mapped via `ACTION_TO_ID`, and right-padded with `<PAD>`. A custom `PositionalLabelEncoder` constructs independent class vocabularies per position $0 \dots 47$, isolating static positions (e.g., guaranteed padding beyond length limits) to circumvent degenerate multi-class classification errors.
4. **Multi-Output Execution:** The model zoo is wrapped using `MultiOutputClassifier(estimator, n_jobs=-1)`, fitting independent binary or multiclass estimators per target dimension.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 4.1 Statistical Inference Engine (`src/statistics.py` & `experiment1/stats.py`)
To overcome the limitations of asymptotic parametric tests on small sample sizes ($N_{\text{seeds}} = 10$), the framework implements robust non-parametric statistical metrics:
- **Bootstrap Confidence Interval:** Calculates 95% empirical bootstrap intervals over $B = 10,000$ resamples:
  $$\hat{\theta}^*_b = \frac{1}{S} \sum_{s=1}^S \text{gap}_s^{*b}, \quad \text{CI}_{0.95} = \left[ \text{Percentile}\left(\hat{\theta}^*, 2.5\right), \text{Percentile}\left(\hat{\theta}^*, 97.5\right) \right]$$
- **Paired Wilcoxon Signed-Rank Test:** Evaluates whether an ensemble's per-seed gap vector significantly exceeds that of the Decision Tree baseline:
  $$W = \min(W^+, W^-), \quad W^+ = \sum_{d_i > 0} \text{Rank}(|d_i|), \quad d_i = \text{gap}_{\text{ensemble}, i} - \text{gap}_{\text{baseline}, i}$$
- **Cliff's Delta ($\delta$):** Non-parametric effect size quantifying the degree of dominance between distributions:
  $$\delta = \frac{\#(\text{gap}_E > \text{gap}_B) - \#(\text{gap}_E < \text{gap}_B)}{n_E \cdot n_B}$$
  Where $|\delta| < 0.147$ indicates negligible effect, $0.147 \le |\delta| < 0.33$ small, $0.33 \le |\delta| < 0.474$ medium, and $|\delta| \ge 0.474$ large effect size.
- **Holm-Bonferroni Step-Down FWER Adjustment:** Corrects for Family-Wise Error Rate across the 7 simultaneous hypothesis tests vs. the single baseline:
  $$p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}, \quad \text{Reject } H_{(k)} \text{ if } p_{(k)} \le \frac{\alpha}{M - k + 1}$$

### 4.2 Positional Label Encoding Architecture (`src/encoding.py`)
Standard multi-output classification breaks down when certain target sequence positions exhibit degenerate distributions. In SCAN, action sequences range in length up to 48 tokens. For high-index positions, training sets may contain exclusively `<PAD>` tokens. Standard implementations of estimators (such as `xgboost`) crash or throw exceptions when presented with target classes $Y_{:, j}$ containing only $1$ unique class or non-contiguous integers.

The `PositionalLabelEncoder` resolves this:
```python
class PositionalLabelEncoder:
    def fit(self, y_train):
        for pos in range(self.max_length):
            col = y_train[:, pos]
            unique = np.unique(col)
            if len(unique) == 1:
                self.constant_positions_[pos] = int(unique[0])
                self.encoders_.append(None)
            else:
                encoder = LabelEncoder()
                encoder.fit(col)
                self.encoders_.append(encoder)
        return self
```
During inference, positions registered in `constant_positions_` bypass model evaluation and directly emit the constant primitive, guaranteeing 100% structural stability across arbitrary tree classifiers.

### 4.3 Nearest Primitive Score Formulation (`experiment1/metrics.py`)
In Variant A, where target classes are withheld from training, standard zero-one accuracy is identically $0.0$ for all models. To quantify whether an ensemble learns partial primitive structure, the codebase introduces the **Nearest Primitive Score (NPS)**. For a held-out test tuple $(p_1, p_2)$ with label string $L = p_1\_p_2$:
1. Let $\mathcal{C}_{\text{train}}$ denote the set of observed training class labels.
2. Partition $\mathcal{C}_{\text{train}}$ into related classes $\mathcal{C}_{\text{rel}} = \{c \in \mathcal{C}_{\text{train}} \mid p_1 \in c \lor p_2 \in c\}$ and unrelated classes $\mathcal{C}_{\text{unrel}} = \mathcal{C}_{\text{train}} \setminus \mathcal{C}_{\text{rel}}$.
3. Compute the mean probability assigned to related classes versus unrelated classes:
   $$\text{NPS}(x) = \frac{1}{|\mathcal{C}_{\text{rel}}|} \sum_{c \in \mathcal{C}_{\text{rel}}} P(\hat{y} = c \mid x) - \frac{1}{|\mathcal{C}_{\text{unrel}}|} \sum_{u \in \mathcal{C}_{\text{unrel}}} P(\hat{y} = u \mid x)$$
A model capturing primitive-level compositionality allocates positive excess probability mass to training classes sharing underlying operations ($\text{NPS} > 0$), while a model operating via unguided memorization yields $\text{NPS} \approx 0$.

### 4.4 Diversity Engine & Pairwise Disagreement (`experiment1/experiment4_diversity.py`)
To test Hypothesis H2, ensemble diversity is formalized through **Pairwise Prediction Disagreement**:
$$D(\mathcal{E}, X) = \frac{2}{M(M-1)} \sum_{i=1}^M \sum_{j=i+1}^M \left[ \frac{1}{N} \sum_{k=1}^N \mathbb{I}\left( h_i(x_k) \neq h_j(x_k) \right) \right]$$
Where $M$ is the number of base estimators ($n\_estimators$) and $N$ is the sample size. Vectorized over test matrices, this measures the average fraction of predictions where two randomly chosen trees in the forest disagree.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 5.1 Experiment 1: Synthetic Arithmetic Benchmark Results

#### 5.1.1 The Variant A Collapse & Nearest Primitive Score
Under the original methodology split (Variant A), where 4 classes are withheld from $\mathcal{D}_{\text{train}}$, empirical validation over 10 seeds confirmed that $\text{acc}_{\text{compo}} = 0.000$ across all 8 models identically. The generalization gap was mathematically identical to in-distribution accuracy: $\text{gap} \equiv \text{acc}_{\text{IID}}$.

Evaluating the Nearest Primitive Score (NPS) revealed distinct latent primitive structure across model families:
- **Bagging & Random Forest:** Maintained positive primitive alignment ($\text{NPS} \approx 0.071 - 0.082$).
- **Stacking & Voting:** Retained primitive structure ($\text{NPS} \approx 0.075$).
- **AdaBoost (Depth 3):** Suffered complete loss of primitive structure ($\text{NPS} \approx 0.0002$), indicating that shallow boosted stumps completely fragment when required to extrapolate composite probability mass.

#### 5.1.2 Variant B Headline Results (Disjoint Input Region)
Under Variant B, where all 20 classes exist in training but target pairs are evaluated exclusively on unobserved numeric ranges ($x \ge 0$), non-zero compositional accuracy emerged.

| Model Identifier | Mean $\text{Acc}_{\text{IID}}$ | Mean $\text{Acc}_{\text{compo}}$ | Mean Gap ($\Delta_{\text{CG}}$) | 95% Bootstrap CI | Holm-Corrected $p$ | Significant vs Baseline? |
|---|---|---|---|---|---|---|
| **DecisionTree** (Baseline) | $0.5062$ | $\mathbf{0.0642}$ | $\mathbf{0.4420}$ | $[0.3705, 0.5063]$ | — | — |
| **AdaBoost** (Depth 3) | $0.4576$ | $0.0000$ | $0.4576$ | $[0.4212, 0.5000]$ | $0.8457$ | **False** (Underfitting) |
| **Bagging** | $0.5475$ | $0.0196$ | $0.5279$ | $[0.4825, 0.5573]$ | $0.0137$ | **True** ($p < 0.05$) |
| **RandomForest** | $0.6119$ | $0.0196$ | $0.5923$ | $[0.5468, 0.6246]$ | $0.0137$ | **True** ($p < 0.05$) |
| **XGBoost** | $0.8587$ | $0.0000$ | $0.8587$ | $[0.8488, 0.8690]$ | $0.0137$ | **True** ($p < 0.05$) |
| **Voting** | $0.8792$ | $0.0196$ | $0.8596$ | $[0.8167, 0.8873]$ | $0.0137$ | **True** ($p < 0.05$) |
| **Stacking** | $0.8835$ | $0.0208$ | $0.8627$ | $[0.8192, 0.8905]$ | $0.0137$ | **True** ($p < 0.05$) |
| **GradientBoosting** | $\mathbf{0.8757}$ | $0.0000$ | $\mathbf{0.8757}$ | $[0.8650, 0.8872]$ | $0.0137$ | **True** ($p < 0.05$) |

*Empirical Confirmation of H1:* Six of the seven ensembles exhibited a significantly larger compositional generalization gap than the single decision tree baseline ($p = 0.0137$ vs. baseline gap of $0.4420$). While ensembling increases IID performance from $50.6\%$ up to $88.4\%$, it produces minimal or zero transfer to out-of-distribution numeric combinations ($\text{Acc}_{\text{compo}} \le 2.08\%$).

#### 5.1.3 AdaBoost Capacity Check & Resolution of the Underfitting Confound
The apparent non-significance of default AdaBoost ($p = 0.8457$) was investigated via tree depth capacity matching:

| Model Architecture | Base Learner Depth | Mean $\text{Acc}_{\text{IID}}$ | Mean $\text{Acc}_{\text{compo}}$ | Mean Gap ($\Delta_{\text{CG}}$) | 95% Bootstrap CI | Holm $p$-value |
|---|---|---|---|---|---|---|
| **DecisionTree** (Ref) | 6 | $0.5062$ | $0.0642$ | $0.4420$ | $[0.3705, 0.5063]$ | — |
| **AdaBoost** (Original) | 3 | $0.4576$ | $0.0000$ | $0.4576$ | $[0.4212, 0.5000]$ | $0.8457$ |
| **AdaBoost** (Capacity-Matched)| 6 | $\mathbf{0.7848}$ | $0.0000$ | $\mathbf{0.7848}$ | $[0.7723, 0.7973]$ | $\mathbf{0.0039}$ |

When matched to base learner depth 6, AdaBoost IID accuracy surged from $45.8\%$ to $78.5\%$, while compositional accuracy remained stalled at $0.0000$. The resulting gap ($0.7848$) became statistically significant ($p = 0.0039$), confirming that AdaBoost's initial parity with the baseline was a pathological artifact of capacity-constrained underfitting.

#### 5.1.4 Group-Level Test of Hypothesis H3 (Boosting vs. Bagging)
Testing H3 as a direct paired group-level comparison ($\text{Mean}_{\text{Boosting}}$ vs. $\text{Mean}_{\text{Bagging}}$ across 10 seeds):

| Aggregation Comparison Setting | Boosting Group Mean Gap | Bagging Group Mean Gap | Wilcoxon $W$ | Exact $p$-value | Result |
|---|---|---|---|---|---|
| **Primary (AdaBoost Depth 3 + GB)** | $0.6666$ $[0.6452, 0.6920]$ | $0.5601$ $[0.5155, 0.5897]$ | $0.0$ | $\mathbf{0.00195}$ | **H3 Supported** |
| **Capacity-Matched (AdaBoost Depth 6 + GB)**| $\mathbf{0.8302}$ $[0.8207, 0.8396]$ | $0.5601$ $[0.5155, 0.5897]$ | $0.0$ | $\mathbf{0.00195}$ | **H3 Strongly Supported** |

In both conditions, boosting algorithms developed significantly wider compositional gaps than bagging algorithms ($p = 0.00195$). Sequential reweighting on residual error concentrates split-finding heuristics along the training manifold, impairing domain-shift extrapolation.

#### 5.1.5 Feature Sensitivity Ablation (With vs Without Derived Features)
To confirm that findings were not driven by feature engineering leakage (`diff`, `ratio`, `sign_y`), models were re-evaluated using strictly raw inputs $(x, y)$:

| Model | Gap (With Derived Features) | Sig. vs Baseline | Gap (Raw $x, y$ Only) | Sig. vs Baseline | Robustness Status |
|---|---|---|---|---|---|
| **DecisionTree** | $0.4420$ | — | $0.2734$ | — | Baseline |
| **RandomForest** | $0.5923$ | True ($p=0.0137$) | $0.3967$ | True ($p=0.0137$) | Stable |
| **Bagging** | $0.5279$ | True ($p=0.0137$) | $0.3355$ | True ($p=0.0137$) | Stable |
| **AdaBoost (d=3)** | $0.4576$ | False ($p=0.8457$) | $0.2989$ | False ($p=0.9023$) | Stable |
| **GradientBoosting**| $0.8757$ | True ($p=0.0137$) | $0.7874$ | True ($p=0.0137$) | Stable |
| **XGBoost** | $0.8587$ | True ($p=0.0137$) | $0.7622$ | True ($p=0.0137$) | Stable |
| **Voting** | $0.8596$ | True ($p=0.0137$) | $0.8395$ | True ($p=0.0137$) | Stable |
| **Stacking** | $0.8627$ | True ($p=0.0137$) | $0.8491$ | True ($p=0.0137$) | Stable |

Dropping derived features uniformly compressed gap magnitudes, but the inferential decision matrix remained invariant: all ensembles except shallow AdaBoost exhibited significantly larger compositional vulnerability than a single decision tree.

#### 5.1.6 Qualitative Error Analysis: Near-Miss vs Reversed-Order Mechanics
Evaluation of misclassified instances ($N = 2,400$ evaluations per model over 10 seeds) across Variant B revealed structured failure modes:

| Model Architecture | Error Rate | Near-Miss Rate (Shares Primitive) | Reversed-Order Rate ($f_1 \circ f_2 \to f_2 \circ f_1$) | Random Guess Expectation |
|---|---|---|---|---|
| **DecisionTree** | $0.9358$ | $0.9670$ | $0.5159$ | Near-miss: $0.6842$ |
| **RandomForest** | $0.9804$ | $0.9704$ | $0.4312$ | Reversed: $0.0526$ ($1/19$) |
| **Bagging** | $0.9804$ | $0.9703$ | $\mathbf{0.5368}$ | Reversed: $0.0526$ |
| **AdaBoost** | $1.0000$ | $0.9871$ | $0.4071$ | Reversed: $0.0526$ |
| **GradientBoosting**| $1.0000$ | $0.9838$ | $0.4800$ | Reversed: $0.0526$ |
| **XGBoost** | $1.0000$ | $0.9833$ | $0.4567$ | Reversed: $0.0526$ |
| **Voting** | $0.9804$ | $0.9830$ | $0.4959$ | Reversed: $0.0526$ |
| **Stacking** | $0.9792$ | $\mathbf{0.9861}$ | $0.4315$ | Reversed: $0.0526$ |

- **Primitive Recovery (Near-Miss):** In $96.7\% - 98.7\%$ of error cases, models predicted a label containing at least one correct constituent primitive (vs. $68.4\%$ chance baseline).
- **Order-Binding Collapse:** Between $40.7\%$ and $53.7\%$ of all errors represented **exact reversed-order permutations** (e.g., true `mul2_sq` at $x=36, y=5184$ predicted as `sq_mul2`). This represents an $8\times - 10\times$ enrichment over the uniform chance baseline ($5.26\%$), illustrating that tree ensembles successfully isolate constituent sub-functions, but fail to generalize temporal/compositional operator binding across novel input regimes.

---

### 5.2 Experiment 4: Base Learner Diversity Ablation Results

Hypothesis H2 asserts that increased ensemble diversity promotes compositional generalization, predicting a negative Spearman rank correlation between Pairwise Disagreement Diversity and the Compositional Generalization Gap ($r_s < 0$).

#### 5.2.1 Empirical Diversity vs. Gap Sweep
A grid sweep evaluating $N_{\text{estimators}} \in [1, 5, 10, 25, 50, 100, 200, 400]$ across $\text{max\_features} \in [0.3, 0.6, \text{'sqrt'}, 1.0]$ over 10 seeds ($N = 320$ fits, $N=280$ multi-tree evaluations):
- **Overall Spearman Rank Correlation:**
  $$r_s = \mathbf{+0.1689}, \quad 95\% \text{ Bootstrap CI } [0.0481, 0.2895], \quad N = 280$$
- **Finding:** The correlation is statistically significant and **strictly positive**, directly contradicting Hypothesis H2. Greater ensemble diversity is associated with a wider compositional gap.

```
       Diversity vs. Compositional Gap Across Subspace Sweeps
       ------------------------------------------------------
       max_features = 0.3  (Highest Diversity: 0.540) ──> Acc_compo: 0.016
       max_features = 0.6  (Moderate Diversity: 0.454) ─> Acc_compo: 0.017
       max_features = sqrt (Default Diversity:  0.496) ─> Acc_compo: 0.021
       max_features = 1.0  (Lowest Diversity:   0.299) ─> Acc_compo: 0.030 [BEST]
```

#### 5.2.2 Decoupling Feature Subsampling from Tree Count
Disaggregating the sweep reveals the driving mechanism:

| `max_features` Parameter | Mean Disagreement Diversity | Mean Compositional Gap | Mean $\text{Acc}_{\text{compo}}$ |
|---|---|---|---|
| **$0.3$** (High Subsampling) | $\mathbf{0.5403}$ | $0.5376$ | $0.0163$ |
| **$0.6$** | $0.4539$ | $0.5623$ | $0.0171$ |
| **$\text{sqrt}$** | $0.4961$ | $0.5587$ | $0.0212$ |
| **$1.0$** (Full Feature Access)| $\mathbf{0.2987}$ | $\mathbf{0.5108}$ | $\mathbf{0.0300}$ |

- The **least diverse ensemble configuration** (`max_features=1.0`) achieved the highest out-of-distribution compositional accuracy ($3.0\%$) and the lowest gap ($0.5108$).
- Restricting `max_features` artificially inflates pairwise disagreement by denying individual trees access to primary causal split dimensions (e.g., $x, y$). This forces trees to construct secondary, noisy decision boundaries on surrogate features. While this noise averages out favorably on IID test distributions, it degrades structural extrapolation on withheld out-of-distribution domains.

---

### 5.3 Experiment 2: Linguistic Compositionality on SCAN

#### 5.3.1 Exact Match & Sample F1 Empirical Performance
The SCAN benchmark evaluates whether models can compose the primitive action `"jump"` into multi-action sequences when trained only on its atomic manifestation. Ten random seeds ($0 \dots 9$) were executed across the multi-label set prediction framing:

| Model Architecture | IID Exact Match | CG Exact Match | Mean Gap ($\Delta_{\text{EM}}$) | CG Sample F1 | Mean F1 Gap | Wilcoxon vs DT ($p_{\text{corrected}}$) |
|---|---|---|---|---|---|---|
| **DecisionTree** (Baseline) | $1.0000$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | — |
| **AdaBoost** | $1.0000$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ (Not Sig) |
| **Bagging** | $1.0000$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ (Not Sig) |
| **GradientBoosting** | $1.0000$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ (Not Sig) |
| **XGBoost** | $1.0000$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ (Not Sig) |
| **RandomForest** (Default) | $1.0000$ | $\mathbf{0.0043}$ | $\mathbf{0.9957}$ | $0.7881$ | $\mathbf{0.2119}$ | $\mathbf{0.0156}$ (Sig) |
| **Voting** | $1.0000$ | $0.1930$ | $\mathbf{0.8070}$ | $0.8396$ | $\mathbf{0.1604}$ | $\mathbf{0.0156}$ (Sig) |
| **Stacking** | $1.0000$ | $0.8739$ | $\mathbf{0.1261}$ | $0.9768$ | $\mathbf{0.0232}$ | $0.0938$ (Not Sig) |
| **RandomForest_maxfeat_all** | $1.0000$ | $\mathbf{1.0000}$ | $\mathbf{0.0000}$ | $1.0000$ | $\mathbf{0.0000}$ | $1.0000$ (Not Sig) |

#### 5.3.2 Diagnosis of the Random Forest Anomaly
Default Random Forest experienced near-total compositional collapse ($\text{Gap} = 0.9957$, Exact Match $= 0.0043$), while Decision Tree, AdaBoost, Bagging, GradientBoosting, and XGBoost solved the compositional split with zero error ($\text{Gap} = 0.0000$).
- **Per-Label Error Attribution:** Isolating test predictions revealed that Random Forest predicted `I_LOOK`, `I_RUN`, `I_TURN_LEFT`, `I_TURN_RIGHT`, and `I_WALK` with near-perfect fidelity ($>99.9\%$), but emitted `I_JUMP` on only **$0.5\%$ of test examples**, despite `I_JUMP` having an actual ground-truth prevalence of **$100.0\%$** in the compositional test set.
- **The Feature-Subsampling Bottleneck:** In SCAN's bag-of-ngrams representation ($D \approx 2,000$ features), the unigram `"jump"` is present in only $\sim 10\%$ of CG training samples. Under default bagging with $\text{max\_features} = \sqrt{2000} \approx 44$, the probability that any individual decision tree considers the `"jump"` feature at a candidate split node is:
  $$P(\text{feature selected}) \approx \frac{44}{2000} = 0.022 \quad (2.2\%)$$
  Consequently, individual trees construct paths without ever branching on `"jump"`.
- **The Ablation Proof:** Executing the controlled ablation `RandomForest_maxfeat_all` (`max_features=None`, where every tree inspects 100% of features at every split) eliminated the failure mode entirely:
  $$\text{RandomForest\_maxfeat\_all: Exact Match} = 1.0000, \quad \text{Gap} = 0.0000 \quad (\text{across all 10 seeds})$$
  This demonstrates that the observed failure was an artifact of random feature subsampling over sparse text representations, rather than a failure of compositional reasoning.
- **Propagation into Voting & Stacking:** Voting incorporates a default Random Forest ($N=100$) alongside DecisionTree and LogisticRegression. Soft-voting dilution dragged the exact match gap to $0.8070$. In Stacking, logistic meta-regression placed low weight on the compromised RF branch, mitigating the gap to $0.1261$.

---

### 5.4 Cross-Benchmark Synthesis: Testing Hypothesis H4

Hypothesis H4 tests whether the rank-ordering of ensemble architectures by compositional vulnerability is preserved across structurally divergent tasks:
- **Experiment 1 Task:** Dense continuous arithmetic regression/classification ($x, y \in \mathbb{R}$, numeric order-binding).
- **Experiment 2 Task:** High-dimensional sparse bag-of-ngrams semantic sequence mapping.

#### 5.4.1 Empirical Rank Correlation
Using Kendall's rank correlation ($\tau$) across the 8 primary models:

| Model Architecture | Exp 1 Gap ($\Delta_{\text{arithmetic}}$) | Exp 1 Rank | Exp 2 Gap ($\Delta_{\text{SCAN}}$) | Exp 2 Rank |
|---|---|---|---|---|
| **DecisionTree** (Baseline) | $0.4420$ | 1 | $0.0000$ | 3 (tied) |
| **AdaBoost** (Depth 3) | $0.4576$ | 2 | $0.0000$ | 3 (tied) |
| **Bagging** | $0.5279$ | 3 | $0.0000$ | 3 (tied) |
| **RandomForest** (Default) | $0.5923$ | 4 | $0.9957$ | 8 |
| **XGBoost** | $0.8587$ | 5 | $0.0000$ | 3 (tied) |
| **Voting** | $0.8596$ | 6 | $0.8070$ | 7 |
| **Stacking** | $0.8627$ | 7 | $0.1261$ | 6 |
| **GradientBoosting** | $0.8757$ | 8 | $0.0000$ | 3 (tied) |

$$\text{Kendall's } \tau = \mathbf{+0.1782}, \quad p = \mathbf{0.5661} \quad (N = 8)$$

#### 5.4.2 Scientific Interpretation of H4
Hypothesis H4 is **not supported**. The correlation is weak ($\tau = 0.178$) and statistically non-significant ($p = 0.566$). 

This divergence is mechanistically informative:
1. In Experiment 1, the compositional gap is driven by **algebraic extrapolation limits** on axis-aligned decision trees when classifying unobserved numerical domains. Gradient boosting models that heavily fit local residuals fail catastrophically ($\text{gap} \approx 0.876$).
2. In Experiment 2, the compositional task under a multi-label set representation is trivial for any unconstrained tree that can isolate the unigram token `"jump"`. Five of eight models achieved a gap of identically $0.0000$. The only models exhibiting a gap were those crippled by random subspace feature subsampling (`max_features='sqrt'`).
3. Hence, "compositional generalization failure" in classical ensembles is not a monolithic algorithmic attribute, but is mediated by the interaction between tree inductive biases and representation sparsity.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 6.1 Critical Engineering Trade-offs

| Design Decision | Chosen Implementation | Alternative Rejected | Rationale & Architectural Trade-off |
|---|---|---|---|
| **SCAN Task Formulation** | Multi-Label Set & Positional Multi-Class | Autoregressive Sequence-to-Sequence Generation | Tree-based models lack natural autoregressive generative capabilities without recurrent decoders. Framing as multi-label/positional multi-output allows evaluation of classical ensembles without introducing deep neural components. |
| **Experiment 1 Split Strategy** | Variant B (Withheld Input Range $x \ge 0$) | Variant A (Entirely Withheld Classes) | In Variant A, withheld classes never appear in $\mathcal{D}_{\text{train}}$, forcing zero accuracy by definition. Variant B ensures all classes appear in training, isolating compositional extrapolation over input domains from class discovery. |
| **Ensemble Standardization** | Homogeneous Tree Estimators (`depth=6`) | Freely Tuned Heterogeneous Hyperparameters | Standardizing base tree depth isolates the effect of the aggregation mechanism itself, preventing confounding from differing base model capacities. |
| **Inference Statistics** | Paired Wilcoxon + Holm-Bonferroni ($N=10$) | Standard Student's $t$-tests ($N=5$) | At $N=5$, minimum two-tailed Wilcoxon $p$-values cannot reach $\alpha=0.05$ ($p_{\min} = 0.0625$). Expanding to $N=10$ provides sufficient power ($p_{\min} = 0.00195$) with FWER control. |

### 6.2 Identified Failure Modes & Defensive Countermeasures

#### 1. Sparse Feature Subsampling Pathology
- **Failure Mechanism:** In high-dimensional sparse representations (e.g., bag-of-words or one-hot vectors), standard random forest feature subsampling ($\sqrt{D}$) drastically reduces the probability that rare, compositionally critical tokens are selected for split evaluation.
- **Diagnostic Signal:** Disparity between token-level metrics (e.g., high macro F1) and joint sequence metrics (e.g., collapsed exact match).
- **Countermeasure:** For sparse categorical or NLP tasks, disable feature subsampling (`max_features=None`) or enforce stratified feature grouping to guarantee selection of rare primitive tokens.

#### 2. False Equivalence Through Capacity-Constrained Underfitting
- **Failure Mechanism:** Constraining base estimators to shallow depths (e.g., depth-3 stumps in AdaBoost) can induce severe underfitting on multi-class tasks, artificially shrinking the apparent generalization gap.
- **Diagnostic Signal:** The ensemble exhibits IID performance below that of a single decision tree baseline ($\text{Acc}_{\text{IID, Ensemble}} < \text{Acc}_{\text{IID, Baseline}}$).
- **Countermeasure:** Conduct explicit capacity-matching checks, evaluating whether deepening base estimators restores IID performance and reveals latent generalization gaps.

#### 3. Compositional Operator Inversion (Binding Failure)
- **Failure Mechanism:** Tree ensembles reliably identify constituent functional primitives via marginal feature shifts, but fail to maintain proper operator binding order when inputs extrapolate into unseen numeric regions (e.g., confusing $f_1 \circ f_2$ with $f_2 \circ f_1$).
- **Diagnostic Signal:** Qualitative error enrichment showing elevated reversed-order confusion rates ($40\% - 54\%$) relative to chance baselines ($\sim 5\%$).
- **Countermeasure:** Incorporate explicit asymmetric relational or directional features (e.g., noncommutative invariants, directional path differentials) rather than relying on axis-aligned splits on scalar metrics.

#### 4. The Mathematical Collapse of OOD Metrics (The Variant A Trap)
- **Failure Mechanism:** Structuring a compositional split where target combinations are formulated as novel distinct classes guarantees zero accuracy across all classifiers, rendering performance comparisons across models degenerate.
- **Diagnostic Signal:** Zero variance across all models on test splits ($\text{Acc}_{\text{compo}} = 0.000$).
- **Countermeasure:** Deploy dual evaluation tracks: (1) metric-based diagnostic tracking via the Nearest Primitive Score (NPS) to capture probability mass distribution over related primitives, and (2) domain-shift formulations (Variant B) where primitives and composites are observed during training over constrained sub-regions.
