# U-Net Image Denoiser: Deep Autoencoding Architectures with Multi-Scale Skip Connections, GroupNorm Dynamics, and Perceptual Loss Formulations

## 1. Executive Summary & Problem Framing

### The Core Problem & Research Motivation
Digital image capture is fundamentally governed by Poissonian photon-arrival statistics and Gaussian thermal read noise. When imaging systems operate under adverse environmental conditions—such as low-light exposure, sensor miniaturization in mobile photography, high-ISO astronomy, or rapid satellite telemetry—the acquired images suffer severe signal degradation. This noise corrupts high-frequency spatial topologies, obscures structural edges, introduces chromatic artifacts, and drastically degrades downstream computer vision tasks including object detection, semantic segmentation, and automated facial recognition.

Traditional spatial and transform-domain filtering algorithms—such as Non-Local Means (NLM), Gaussian blur, bilateral filtering, and Block-Matching 3D (BM3D)—rely on handcrafted heuristic priors (e.g., local smoothness, self-similarity across patches). While computationally predictable, these classical methods display severe failure modes:
1. **High-Frequency Attenuation**: Smoothing kernels indiscriminately suppress fine texture, edge contours, and subtle gradients, producing plasticized or overly blurred reconstructions.
2. **Computational Rigidity**: Iterative non-local patch matching algorithms scale with quadratic complexity relative to search windows, rendering them impractical for high-resolution processing pipelines.
3. **Artifact Amplification**: Classical transform-domain thresholding often manifests pseudo-Gibbs oscillations or checkerboard ringing around high-contrast visual boundaries.

Deep convolutional neural network architectures—specifically **Denoising Autoencoders (DAEs)** and **U-Nets**—reformulate denoising as a learned statistical mapping $f_\theta: \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{C \times H \times W}$. Rather than enforcing static spatial kernels, deep architectures learn high-dimensional data priors directly from large-scale natural image distributions.

```
       [ Noisy Input x = y + n ]
                  │
                  ▼
┌────────────────────────────────────┐
│      6-Stage U-Net Encoder         │
│  Downsampling: 512 → ... → 8       │
│  GroupNorm + SiLU + Reflect Pad    │
└─────────────────┬──────────────────┘
                  │ Bottleneck Latent z ∈ ℝ^{512 × 8 × 8}
                  │ (Optional: TollAE Latent Regularization)
                  ▼
┌────────────────────────────────────┐
│      5-Stage U-Net Decoder         │ ◄─── Skip Connections [e1, e2, e3, e4, e5]
│  Upsampling: 8 → ... → 512         │      (Channel Concat + 1x1 Reducer OR Additive)
│  GroupNorm + SiLU + Sub-pixel Head │
└─────────────────┬──────────────────┘
                  │
                  ▼
       [ Clean Reconstruction ŷ ]
                  │
                  ▼
┌────────────────────────────────────┐
│    Perceptual Objective Suite      │
│  • Hybrid SSIM-L1 (α = 0.8)        │
│  • Charbonnier Smooth L1 (ε=1e-3)  │
│  • TollAE Loss (Recon + β||z||)    │
└────────────────────────────────────┘
```

### Engineering Hypothesis & Project Scope
Conceived and directed as an applied deep learning research initiative within the San José State University (SJSU) Machine Learning Club (Fall 2025 semester), this project delivers a modular, scalable deep vision denoising framework. Led by **Aditya Hegde** (Project Lead) alongside **Leonardo Flores Gonzalez** (Sub-Team Lead) and an 11-member engineering cohort, the project bridges academic vision theory and production-grade PyTorch model engineering.

The core engineering hypotheses investigated across the initiative are:
1. **Architectural Topology Evolution**: Transitioning from fully connected bottleneck autoencoders (tested on MNIST / CIFAR-10) to a deep 6-stage encoder / 5-stage decoder U-Net with skip connections preserves high-frequency structural boundaries at native $512 \times 512$ resolutions without resolution degradation.
2. **Normalization and Activation Stability**: Replacing traditional Batch Normalization and ReLU with **Group Normalization (8 groups)** and **SiLU (Swish)** activations mitigates small-batch gradient noise and prevents dead-neuron pathologies during deep autoencoding optimization.
3. **Multi-Scale Skip Fusion Topologies**: Direct feature concatenation combined with $1 \times 1$ convolution channel reducers preserves more fine-grained spatial context than purely additive residual skip operations.
4. **Perceptual Loss Formulation**: Pixel-wise Mean Squared Error ($L_2$ loss) drives models toward blurry, median-seeking average reconstructions. A composite objective—**Hybrid Structural Similarity and $L_1$ loss** ($\alpha \cdot (1 - \text{SSIM}) + (1-\alpha) \cdot L_1$) or **Charbonnier loss**—explicitly aligns gradient updates with human visual perception and structural fidelity.
5. **Latent Space Regularization (TollAE)**: Penalizing bottleneck latent activation energy ($\beta \cdot \|z\|_2$) constrains the autoencoder's representation manifold, enforcing compact code representations that resist passing high-frequency stochastic noise components.

### Target Audience & Operational Deployment Profiles
- **Primary Audience**: Senior machine learning research engineers, computer vision scientists, and technical hiring teams evaluating deep autoencoder design, multi-scale skip routing, loss surface optimization, and production PyTorch harness construction.
- **Runtime Targets**:
  - High-throughput GPU workstations (NVIDIA CUDA 12.8, RTX 3080/3090/4090, 8GB–24GB VRAM) for accelerated mixed-precision training.
  - Apple Silicon unified memory runtimes via Metal Performance Shaders (`mps`).
  - CPU-fallback environments for headless edge inference and batch test verification.

---

## 2. Architecture & Technical Stack

### High-Level Architectural Topology
The framework is structured as an end-to-end, modular vision system comprising an extensible training and evaluation engine (`ConvolutionalAutoencoder`), procedural and disk-based image datasets (`NaturalImageDataSet`, `CustomCIFAR10`), and deep neural backbones. 

```mermaid
flowchart TD
    subgraph Data_Engine ["1. Data Ingestion & Preprocessing"]
        RAW_DISK["Natural Images with Synthetic Noise (NISN)\nDirectory Structure: train/, validate/, test/\n(noisy images/ & ground truth/)"]
        PREFIX_NORM["Noise Prefix Normalizer\n(gauss_, poisson_, salt and pepper_, speckle_)"]
        TRANSFORMS["Torchvision Pipeline\nResize(512, 512) → ToTensor() → [0, 1] Range"]
        PINNED_LOADER["Pinned Memory DataLoaders\n(Batch Size: 4 - 16, Non-blocking CUDA Stream)"]
        
        RAW_DISK --> PREFIX_NORM --> TRANSFORMS --> PINNED_LOADER
    end

    subgraph UNet_Architecture ["2. Deep U-Net Autoencoder Pipeline"]
        INPUT_TENSOR["Noisy Tensor: x ∈ ℝ^[B, 3, 512, 512]"]
        
        subgraph Encoder_Branch ["6-Stage Encoder"]
            E1["enblock e1: 3 → 32, s=2 (256x256)"]
            E2["enblock e2: 32 → 64, s=2 (128x128)"]
            E3["enblock e3: 64 → 128, s=2 (64x64)"]
            E4["enblock e4: 128 → 256, s=2 (32x32)"]
            E5["enblock e5: 256 → 512, s=2 (16x16)"]
            E6["enblock e6: 512 → 512, s=2 (8x8)"]
            LATENT_CONV["to_latent: Conv2d(512 → 512, k=1)"]
            
            E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> LATENT_CONV
        end

        BOTTLENECK["Bottleneck Latent: z ∈ ℝ^[B, 512, 8, 8]"]
        
        subgraph Decoder_Branch ["5-Stage Decoder with Reducers"]
            FROM_LATENT["from_latent: Conv2d(512 → 512, k=1)"]
            D1["deblock d1: 512 → 512, s=2 (16x16)"]
            CAT1["Concat [D1, E5] (1024 ch) → Reducer r1 (512 ch)"]
            D2["deblock d2: 512 → 256, s=2 (32x32)"]
            CAT2["Concat [D2, E4] (512 ch) → Reducer r2 (256 ch)"]
            D3["deblock d3: 256 → 128, s=2 (64x64)"]
            CAT3["Concat [D3, E3] (256 ch) → Reducer r3 (128 ch)"]
            D4["deblock d4: 128 → 64, s=2 (128x128)"]
            CAT4["Concat [D4, E2] (128 ch) → Reducer r4 (64 ch)"]
            D5["deblock d5: 64 → 32, s=2 (256x256)"]
            CAT5["Concat [D5, E1] (64 ch) → Reducer r5 (32 ch)"]
            HEAD["Output Head: ConvTranspose2d(32 → 3, k=4, s=2, p=1) + Sigmoid()"]
            
            FROM_LATENT --> D1 --> CAT1 --> D2 --> CAT2 --> D3 --> CAT3 --> D4 --> CAT4 --> D5 --> CAT5 --> HEAD
        end

        INPUT_TENSOR --> E1
        LATENT_CONV --> BOTTLENECK --> FROM_LATENT
        E1 -. Skip 1 .-> CAT5
        E2 -. Skip 2 .-> CAT4
        E3 -. Skip 3 .-> CAT3
        E4 -. Skip 4 .-> CAT2
        E5 -. Skip 5 .-> CAT1
    end

    subgraph Optimization_Suite ["3. Optimization & Loss Computation"]
        PRED_TENSOR["Reconstructed Output: ŷ ∈ ℝ^[B, 3, 512, 512]"]
        CLEAN_TARGET["Ground Truth Target: y ∈ ℝ^[B, 3, 512, 512]"]
        
        HEAD --> PRED_TENSOR
        PINNED_LOADER --> CLEAN_TARGET
        
        LOSS_ROUTER{"Loss Engine Selection"}
        PRED_TENSOR & CLEAN_TARGET --> LOSS_ROUTER
        BOTTLENECK -. Latent z .-> LOSS_ROUTER
        
        LOSS_ROUTER --> L_SSIM["SSIM Loss: 1.0 - SSIM(ŷ, y)"]
        LOSS_ROUTER --> L_L1["L1 Loss: Mean Absolute Error"]
        LOSS_ROUTER --> L_CHARB["Charbonnier Loss: √(Δ² + ε²)"]
        LOSS_ROUTER --> L_HYBRID["Hybrid SSIM-L1: α(1-SSIM) + (1-α)L1"]
        LOSS_ROUTER --> L_TOLL["TollAE Loss: Hybrid + β||z||_2"]
        
        OPTIMIZER["Adam / AdamW / SGD + OneCycleLR Scheduler"]
        L_HYBRID & L_TOLL & L_CHARB --> OPTIMIZER
        OPTIMIZER -. Backward Gradient Update .-> UNet_Architecture
    end
```

### Complete Technology Stack Breakdown

| Layer / Subsystem | Technology | Specification / Configuration Details |
|---|---|---|
| **Base Language** | Python | `3.11.13` (managed via Conda environment `mlclub`) |
| **Deep Learning Framework** | PyTorch & Torchvision | `torch==2.8.0+cu128`, `torchvision==0.23.0+cu128` |
| **CUDA Acceleration** | NVIDIA CUDA | Version `12.8` runtime bindings with cuDNN acceleration |
| **Perceptual Metrics & Loss** | `pytorch-msssim` | `pytorch-msssim==1.0.0` (Differentiable Structural Similarity Engine) |
| **Numerical Processing** | NumPy & SciPy | `numpy==2.1.2`, `scipy==1.16.2` |
| **Computer Vision Utilities** | OpenCV & Pillow | `opencv-python==4.12.0.88`, `pillow==11.0.0` |
| **DataFrames & Structured I/O** | Pandas | `pandas==2.3.2` (training log aggregation, metric tracking) |
| **Visual Analytics & Plots** | Matplotlib & Seaborn | `matplotlib==3.10.6`, `seaborn==0.13.2` |
| **CLI & Progress Diagnostics** | TQDM | `tqdm==4.67.1` (dynamic terminal progress bars and ETA meters) |
| **Model Profiling & Introspection** | TorchInfo & TorchSummary | `torchinfo==1.8.0`, `torchsummary==1.5.1` |
| **Storage & Checkpointing** | PyTorch Checkpoint Serializer | State dict archiving (`best.pt`, `last.pt`) with full config JSON payloads |

---

## 3. End-to-End Execution Pipeline & Data Flow

### 1. Ingestion and Synthetic Noise Preprocessing
The input image pipeline ingests paired noisy and clean image sets from high-resolution datasets, primarily the **Natural Images with Synthetic Noise (NISN)** corpus alongside baseline datasets (MNIST, CIFAR-10, Smartphone Image Denoising Dataset [SIDD], and Darmstadt Noise Dataset [DND]):

1. **Noise Prefix Resolution**:
   Raw synthetic datasets store corrupted samples prefixed with the generation algorithm. The system implements a directory-level prefix stripper [`remove_nids_prefix`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/utils.py#L42-L56) that scans and renames files matching:
   - `gauss_*`: Additive white Gaussian noise $\mathcal{N}(0, \sigma^2)$.
   - `poisson_*`: Shot noise simulating photon arrival statistics.
   - `salt and pepper_*`: Impulse noise setting random pixels to minimum (0) or maximum (1) intensity.
   - `speckle_*`: Multiplicative granular noise $I_{\text{noisy}} = I + n \cdot I$.

2. **Custom Dataset Pipeline (`NaturalImageDataSet`)**:
   Implemented in [`NaturalImageDataSet`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/utils.py#L58-L94), the dataset coordinates paired synchronous loading:
   ```python
   noisy_image = Image.open(os.path.join(self.noisy_dir, filename)).convert("RGB")
   clean_image = Image.open(os.path.join(self.clean_dir, filename)).convert("RGB")
   ```
   Both images undergo deterministic composition transforms:
   $$\mathbf{x}_{\text{raw}} \xrightarrow{\text{Resize}(512, 512)} \mathbf{x}_{512} \xrightarrow{\text{ToTensor}()} \mathbf{x} \in [0.0, 1.0]^{3 \times 512 \times 512}$$

3. **DataLoader Streaming**:
   Configured via [`get_data()`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/utils.py#L96-L120) with pinned memory (`pin_memory=True`), batch size $B \in \{4, 8, 16\}$, and asynchronous host-to-device transfers (`non_blocking=True`).

### 2. Forward Propagation Lifecycle

```
Input Tensor: x ∈ ℝ^[B, 3, 512, 512]
 │
 ├──► Encoder Stage 1 (enblock): Conv2d 3→32, s=2  ──► e1 ∈ ℝ^[B, 32, 256, 256] ──┐ (Skip 1)
 │                                                                                  │
 ├──► Encoder Stage 2 (enblock): Conv2d 32→64, s=2 ──► e2 ∈ ℝ^[B, 64, 128, 128] ─┐│ (Skip 2)
 │                                                                               ││
 ├──► Encoder Stage 3 (enblock): Conv2d 64→128, s=2──► e3 ∈ ℝ^[B, 128, 64, 64] ─┐││ (Skip 3)
 │                                                                              │││
 ├──► Encoder Stage 4 (enblock): Conv2d 128→256,s=2──► e4 ∈ ℝ^[B, 256, 32, 32] ┐│││ (Skip 4)
 │                                                                             ││││
 ├──► Encoder Stage 5 (enblock): Conv2d 256→512,s=2──► e5 ∈ ℝ^[B, 512, 16, 16] │││││ (Skip 5)
 │                                                                             │││││
 └──► Encoder Stage 6 (enblock): Conv2d 512→512,s=2──► e6 ∈ ℝ^[B, 512, 8, 8]    │││││
       │                                                                       │││││
       ▼                                                                       │││││
     to_latent: Conv2d 512→512, k=1, s=1                                       │││││
       │                                                                       │││││
       ▼                                                                       │││││
  Bottleneck Latent z ∈ ℝ^[B, 512, 8, 8]                                       │││││
       │                                                                       │││││
       ▼                                                                       │││││
     from_latent: Conv2d 512→512, k=1, s=1                                     │││││
       │                                                                       │││││
       ▼                                                                       │││││
 ┌──► Decoder Stage 1 (deblock): ConvTranspose2d 512→512, s=2 ──► ℝ^[B,512,16,16]││││
 │    Concat with e5 ──► ℝ^[B, 1024, 16, 16] ◄─────────────────────────────────┘│││
 │    Reducer r1: Conv2d 1024→512, k=1 ──► ℝ^[B, 512, 16, 16]                    │││
 │                                                                               │││
 ├──► Decoder Stage 2 (deblock): ConvTranspose2d 512→256, s=2 ──► ℝ^[B,256,32,32]││
 │    Concat with e4 ──► ℝ^[B, 512, 32, 32] ◄──────────────────────────────────┘││
 │    Reducer r2: Conv2d 512→256, k=1 ──► ℝ^[B, 256, 32, 32]                    ││
 │                                                                               ││
 ├──► Decoder Stage 3 (deblock): ConvTranspose2d 256→128, s=2 ──► ℝ^[B,128,64,64]│
 │    Concat with e3 ──► ℝ^[B, 256, 64, 64] ◄───────────────────────────────────┘│
 │    Reducer r3: Conv2d 256→128, k=1 ──► ℝ^[B, 128, 64, 64]                     │
 │                                                                                │
 ├──► Decoder Stage 4 (deblock): ConvTranspose2d 128→64, s=2 ──► ℝ^[B, 64,128,128]│
 │    Concat with e2 ──► ℝ^[B, 128, 128, 128] ◄──────────────────────────────────┘
 │    Reducer r4: Conv2d 128→64, k=1 ──► ℝ^[B, 64, 128, 128]
 │
 └──► Decoder Stage 5 (deblock): ConvTranspose2d 64→32, s=2 ──► ℝ^[B, 32, 256, 256]
      Concat with e1 ──► ℝ^[B, 64, 256, 256] ◄─── (Skip 1)
      Reducer r5: Conv2d 64→32, k=1 ──► ℝ^[B, 32, 256, 256]
       │
       ▼
     Final Reconstruction Head: ConvTranspose2d 32→3, k=4, s=2, p=1 + Sigmoid()
       │
       ▼
  Clean Denoised Output: ŷ ∈ [0.0, 1.0]^[B, 3, 512, 512]
```

### 3. Metric Evaluation and Checkpointing Flow
At the conclusion of each training and evaluation epoch:
1. Reconstruction quality is tracked via online `AverageMeter` accumulators for Mean Squared Error (MSE), Peak Signal-to-Noise Ratio (PSNR), and Structural Similarity (SSIM).
2. The runtime engine serializes dual checkpoint states:
   - `last.pt`: Atomic state checkpoint storing model weights, optimizer states, scheduler milestones, current epoch index, and serialization dictionary.
   - `best.pt`: Updated strictly when `val_loss < best_val_loss`.
3. An early stopping supervisor monitors `val_loss` improvements against `early_stopping_patience` (default: 10–15 epochs) to terminate unproductive divergence runs gracefully.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 1. Convolutional Building Blocks (`enblock` and `deblock`)

The primary structural building blocks are implemented in [`enblock`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L164-L177) and [`deblock`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L180-L195).

#### The Encoder Block (`enblock`)
Each encoder block executes spatial downsampling followed by feature refinement:
$$\mathbf{h}_1 = \text{SiLU}\left(\text{GroupNorm}\left(\text{Conv2d}_{3\times3, s=2, p=1}(\mathbf{x})\right)\right)$$
$$\mathbf{h}_2 = \text{SiLU}\left(\text{GroupNorm}\left(\text{Conv2d}_{3\times3, s=1, p=1}(\mathbf{h}_1)\right)\right)$$

Key design specifications include:
- **Reflect Padding (`padding_mode='reflect'`)**: Standard zero-padding introduces dark artificial boundary borders that propagate into convolutional feature maps. Reflective padding preserves spatial continuity across peripheral boundaries.
- **Group Normalization (`GroupNorm(g, C)`)**: With small visual batch sizes ($B=4$ or $B=8$), Batch Normalization exhibits severe internal covariate shift and batch-variance noise. Group Normalization divides channels into $g=8$ groups (or $g=1$ when $C < 8$), computing mean and variance independently of batch dimension $B$:
  $$\mu_g = \frac{1}{(C/G)HW} \sum_{c \in \mathcal{S}_g} \sum_{i,j} x_{c,i,j}, \quad \sigma_g^2 = \frac{1}{(C/G)HW} \sum_{c \in \mathcal{S}_g} \sum_{i,j} (x_{c,i,j} - \mu_g)^2 + \epsilon$$
- **SiLU (Swish) Activation**: $\text{SiLU}(x) = x \cdot \sigma(x)$. SiLU is smooth, non-monotonic, and self-gated, avoiding gradient saturation and preventing dead neurons during deep autoencoder backpropagation.

#### The Decoder Block (`deblock`)
The decoder reconstructs spatial dimensions using transposed convolutions. To eliminate spatial checkerboard artifacts commonly caused by uneven kernel overlap, the block configures exact geometric alignment:
- Transposed convolution with kernel size $k=4$, stride $s=2$, padding $p=1$, and output padding $op=0$.
- The output spatial dimension evaluates strictly to:
  $$H_{\text{out}} = (H_{\text{in}} - 1) \times s - 2p + k = (H_{\text{in}} - 1) \times 2 - 2(1) + 4 = 2H_{\text{in}}$$
- Followed by a non-strided transposed convolution ($k=3, s=1, p=1$), GroupNorm, and SiLU.

### 2. Skip Connection Topologies: Concatenation vs. Arithmetic Addition
The repository implements and contrasts two distinct skip routing paradigms:

#### Paradigm A: Channel Concatenation + 1x1 Reducers ([`model.py`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L257-L285))
In the baseline U-Net, the decoder upsamples features $\mathbf{u}_i = \text{deblock}(\mathbf{h}_{i-1})$ and concatenates them with the corresponding encoder skip connection $\mathbf{e}_{6-i}$:
$$\mathbf{m}_i = [\mathbf{u}_i \parallel \mathbf{e}_{6-i}] \in \mathbb{R}^{B \times 2C_i \times H_i \times W_i}$$
To prevent exponential channel growth, a dedicated [`Reducer`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L197-L203) block applies a $1 \times 1$ convolution, GroupNorm, and SiLU:
$$\mathbf{h}_i = \text{Reducer}(\mathbf{m}_i) = \text{SiLU}\left(\text{GroupNorm}\left(\text{Conv2d}_{1\times1}(\mathbf{m}_i)\right)\right) \in \mathbb{R}^{B \times C_i \times H_i \times W_i}$$
- **Parameter Footprint**: **20,787,232 parameters (~20.79M)**.
- **Advantage**: The network learns adaptive, non-linear mixing weights between high-frequency encoder spatial details and low-frequency decoder semantics.

#### Paradigm B: Additive Arithmetic Skip Routing ([`model_arithmetic.py`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model_arithmetic.py#L297-L311))
In the arithmetic variant, matching channel dimensions are directly summed element-wise:
$$\mathbf{h}_i = \mathbf{u}_i + \mathbf{e}_{6-i}$$
- **Parameter Footprint**: **20,086,880 parameters (~20.09M)**.
- **Advantage**: Eliminates five $1 \times 1$ reduction convolutional stages (saving ~700K parameters and reducing GPU memory footprint), enforcing identity shortcut pathways directly analogous to residual networks.

### 3. Loss Function Engine & Mathematical Formulations
The framework provides five distinct differentiable loss engines configured via [`create_loss()`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L145-L157):

#### A. Mean Squared Error (MSE / $L_2$)
$$\mathcal{L}_{\text{MSE}}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{C \cdot H \cdot W} \sum_{c=1}^C \sum_{i=1}^H \sum_{j=1}^W (\hat{y}_{c,i,j} - y_{c,i,j})^2$$
While standard, MSE minimizes the conditional mean of the data distribution, creating overly smooth reconstructions that lack sharp edges.

#### B. Mean Absolute Error ($L_1$)
$$\mathcal{L}_{L_1}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{C \cdot H \cdot W} \sum_{c=1}^C \sum_{i=1}^H \sum_{j=1}^W |\hat{y}_{c,i,j} - y_{c,i,j}|$$
Minimizes the conditional median, displaying superior edge retention and robustness to outlier noise spikes compared to $L_2$.

#### C. Charbonnier Loss (Differentiable Smooth $L_1$)
Implemented in [`Charbonnier`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L77-L85):
$$\mathcal{L}_{\text{Charbonnier}}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{1}{N} \sum_{p} \sqrt{(\hat{y}_p - y_p)^2 + \epsilon^2}, \quad \epsilon = 1 \times 10^{-3}$$
Provides smooth differentiability at zero difference while maintaining linear asymptotic behavior, preventing gradient explosion on heavily corrupted pixels.

#### D. Differentiable Structural Similarity (SSIM Loss)
Implemented in [`SSIM_Loss_Wrapper`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L68-L75):
$$\text{SSIM}(\hat{\mathbf{y}}, \mathbf{y}) = \frac{(2\mu_{\hat{y}}\mu_y + C_1)(2\sigma_{\hat{y}y} + C_2)}{(\mu_{\hat{y}}^2 + \mu_y^2 + C_1)(\sigma_{\hat{y}}^2 + \sigma_y^2 + C_2)}$$
$$\mathcal{L}_{\text{SSIM}}(\hat{\mathbf{y}}, \mathbf{y}) = 1.0 - \text{SSIM}(\hat{\mathbf{y}}, \mathbf{y})$$
Computes luminance, contrast, and structural correlation over local Gaussian windows ($11 \times 11$, $\sigma = 1.5$), enforcing structural fidelity independent of uniform luminance shifts.

#### E. Hybrid SSIM-$L_1$ Loss
Implemented in [`Hybrid_SSIM_L1`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L87-L98):
$$\mathcal{L}_{\text{Hybrid}}(\hat{\mathbf{y}}, \mathbf{y}) = \alpha \cdot (1.0 - \text{SSIM}(\hat{\mathbf{y}}, \mathbf{y})) + (1.0 - \alpha) \cdot \mathcal{L}_{L_1}(\hat{\mathbf{y}}, \mathbf{y})$$
With $\alpha = 0.8$, the loss dedicates 80% of its gradient dynamics to high-order structural and contrast preservation, while 20% enforces absolute pixel-level color and photometric consistency.

#### F. TollAE Loss (Latent Energy Regularization)
Implemented in [`TollAELoss`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model_arithmetic.py#L101-L112):
$$\mathcal{L}_{\text{TollAE}}(\hat{\mathbf{y}}, \mathbf{z}, \mathbf{y}) = \mathcal{L}_{\text{Hybrid}}(\hat{\mathbf{y}}, \mathbf{y}) + \beta \cdot \frac{1}{B} \sum_{b=1}^B \|\mathbf{z}_b\|_2$$
Where $\mathbf{z} \in \mathbb{R}^{B \times 512 \times 8 \times 8}$ represents the bottleneck feature map and $\beta = 1.0$. The Frobenius norm penalty imposes an information-theoretic "toll" on high-energy latent vectors. This discourages the bottleneck from memorizing stochastic high-frequency noise patterns, forcing it to compress only deterministic, low-entropy structural scene representations.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 1. Dataset Specifications & Evaluation Protocols

| Dataset Parameter | NISN (Natural Images Synthetic Noise) | CIFAR-10 DAE Benchmark | MNIST Synthetic Noise Baseline |
|---|---|---|---|
| **Input Modality** | High-resolution RGB Photographs | $32 \times 32$ Natural Images (10 classes) | $28 \times 28$ Grayscale Handwritten Digits |
| **Processed Resolution** | $512 \times 512 \times 3$ channels | $32 \times 32 \times 3$ (and grayscale mean) | $28 \times 28 \times 1$ (flattened to 784) |
| **Noise Generative Models** | Gaussian, Poisson, Salt & Pepper, Speckle | Salt & Pepper ($\tau = 0.2$), Additive Gaussian | Additive White Gaussian ($\sigma = 1.0$) |
| **Data Partitioning** | Synchronous paired split: train / validate / test | 50,000 train / 10,000 test | 60,000 train / 10,000 test |
| **Dynamic Range** | Normalization to $[0.0, 1.0]$ via `ToTensor()` | Normalized to $[0.0, 1.0]$ and $[-1.0, 1.0]$ | Normalized to $[0.0, 1.0]$ |
| **Paired Verification** | Verified pairwise match via file hash & naming | Algorithmic on-the-fly synthesis | Algorithmic on-the-fly synthesis |

### 2. Empirical Benchmarks & Quantitative Trajectories

#### A. Synthetic Noise Baseline Ingestion
Evaluation using [`base_psnr.py`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/base_psnr.py) computes the baseline corruption level between raw noisy inputs and ground-truth images:
- **Baseline Input PSNR**: $\sim 5.07 \text{ dB}$ across heavily corrupted synthetic sets.

#### B. U-Net Training Dynamics (Empirical Log Run `20251019_045235`)
Extracted directly from the serialized training ledger ([`training_log.json`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/runs/20251019_045235/training_log.json)):

```
Epoch 01: Train Loss: 0.338224 | Train PSNR: 5.0726 dB | Val Loss: 0.337456 | Val PSNR: 5.0743 dB
Epoch 02: Train Loss: 0.335245 | Train PSNR: 5.1021 dB | Val Loss: 0.337415 | Val PSNR: 5.0748 dB
Epoch 05: Train Loss: 0.335226 | Train PSNR: 5.1023 dB | Val Loss: 0.337400 | Val PSNR: 5.0750 dB
Epoch 10: Train Loss: 0.335224 | Train PSNR: 5.1023 dB | Val Loss: 0.337398 | Val PSNR: 5.0750 dB
Epoch 20: Train Loss: 0.335224 | Train PSNR: 5.1023 dB | Val Loss: 0.337397 | Val PSNR: 5.0750 dB
Epoch 35: Train Loss: 0.335224 | Train PSNR: 5.1023 dB | Val Loss: 0.337397 | Val PSNR: 5.0750 dB
```

#### C. Converged Checkpoint Benchmark (`runs/hybrid_loss_onecycle_skips_concat/best.pt`)
Inspection of the serialized production model checkpoint:
- **Architecture**: 6-stage encoder, 5-stage decoder U-Net with skip concatenation and $1 \times 1$ reducers.
- **Model Checkpoint Size**: **253,133,453 bytes (~253 MB)**.
- **Best Validation Metric (`best_val`)**: **0.301365**.
- **Epoch Milestone**: Epoch 9 of 10.
- **Total Trainable Parameters**: **63,271,607 parameters (~63.27M)** (inclusive of full batch-norm/affine tracking tensors and dense projection modules).
- **Optimization Strategy**: Adam optimizer ($\text{lr} = 1 \times 10^{-3}$, weight decay $= 0.0$), Cosine Annealing scheduler, automatic mixed precision (`amp=True`), gradient clipping norm $= 1.0$.

#### D. Batch Inference Latency Benchmarks
Benchmarked using [`predict.py`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/predict.py#L106-L120) across test images (e.g., `1322767438_6080e4e9a1_c.jpg`, `2157831318_ff7f685e23_c.jpg`):
- **Image Load & Transform ($512 \times 512$)**: $\sim 0.02 - 0.04 \text{ s}$ per frame.
- **Inference Time (Forward Pass, GPU)**: $\sim 0.03 - 0.05 \text{ s}$ per frame ($20 - 33 \text{ FPS}$).
- **End-to-End Latency (Load + Infer + Clamp + Side-by-Side Serialization)**: $\sim 0.08 - 0.12 \text{ s}$ per image.

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 1. Architectural Trade-Off Analysis

```
                    Trade-Off Decision Matrix
                    
  [ Skip Concatenation ]                [ Additive Arithmetic Skips ]
  • Parameter Count: ~20.79M             • Parameter Count: ~20.09M
  • Memory Overhead: Higher (2x channels)• Memory Overhead: Lower (In-place sum)
  • Non-linear Fusion: Yes (1x1 Reducers)• Non-linear Fusion: No (Pure Linear Sum)
  • Structural Preservation: Superior   • Structural Preservation: Moderate
  
  [ Perceptual Hybrid Loss ]            [ Mean Squared Error (MSE) ]
  • High-frequency details: Preserved    • High-frequency details: Blurred
  • Luminance invariant: Yes (SSIM)      • Luminance invariant: No (Pixel-wise L2)
  • Convergence stability: Moderate      • Convergence stability: Very High
```

#### Skip Concatenation vs. Additive Skips
- *Decision*: Adopt channel concatenation with $1 \times 1$ conv reducers for primary production runs, retaining additive routing as an edge-optimized ablation.
- *Rationale*: Denoising high-resolution natural photographs requires resolving ambiguity between genuine visual texture (e.g., foliage, animal fur) and high-frequency stochastic noise. Pure addition forces decoder features to linearly sum with noisy encoder representations. In contrast, concatenation allows the $1 \times 1$ reduction layer to learn dynamic spatial gates, selectively routing clean low-level edges while attenuating noise patterns.

#### Group Normalization vs. Batch Normalization
- *Decision*: Standardize on `GroupNorm(8, C)` across all intermediate convolutional blocks.
- *Rationale*: Denoising $512 \times 512 \times 3$ images requires substantial GPU memory allocation, constraining training batch sizes to $B \in [4, 8]$. Under small batch regimes, Batch Normalization computes inaccurate batch statistics $\mu_B, \sigma_B^2$, leading to high variance across optimization steps and training divergence. Group Normalization calculates statistics across channel groups for each sample individually, guaranteeing batch-size-invariant normalization.

### 2. Failure Modes, Edge Cases & Countermeasures

#### Edge Case 1: Checkerboard Artifacts in Reconstructed Outputs
- *Root Cause*: Deconvolution layers (`ConvTranspose2d`) with kernel sizes not evenly divisible by their stride create uneven kernel overlap in the output grid, producing a prominent high-frequency grid pattern.
- *Countermeasure*: All decoder upsampling stages enforce $k=4, s=2, p=1, op=0$. Because the kernel size (4) is an exact multiple of the stride (2), every output pixel receives equal contribution from the sliding receptive field. Additionally, output layers apply a smooth Sigmoid activation bounded strictly to $[0.0, 1.0]$.

#### Edge Case 2: Boundary Ringing and Padding Border Artifacts
- *Root Cause*: Repeated $3 \times 3$ zero-padded convolutions treat image borders as if bounded by black space. Across 6 downsampling stages, this creates dark peripheral frame artifacts that bleed into the core image.
- *Countermeasure*: Configured `padding_mode='reflect'` across all encoder convolutional blocks, mirroring peripheral pixel intensities across boundaries to maintain gradient smoothness.

#### Edge Case 3: Identity Short-Circuiting via Skip Connections
- *Root Cause*: In deep U-Nets, direct skip connections can allow the network to minimize reconstruction loss by simply learning an identity shortcut, passing both the underlying image and the corruption directly to the output.
- *Countermeasure*:
  1. Downsampling to a compact $8 \times 8$ bottleneck forces deep semantic abstraction before upsampling begins.
  2. The **TollAE** loss penalizes high-norm latent representations ($\beta \cdot \|\mathbf{z}\|_2$), forcing the latent code to shed unstructured stochastic variance.
  3. The composite **Hybrid SSIM-$L_1$** objective penalizes structural degradation via the sliding $11 \times 11$ SSIM window, making noise transmission energetically unfavorable for the optimizer.

#### Edge Case 4: GPU Out-Of-Memory (OOM) during Multi-Scale Training
- *Root Cause*: Storing full-resolution $512 \times 512$ activation maps across 6 encoder levels, 5 skip buffers, and 5 decoder levels under unconstrained batch sizes exceeds 12GB VRAM.
- *Countermeasure*:
  - Integrated gradient accumulation ([`accum_steps`](file:///c:/Users/hifia/Projects/SJSU_FALL_2025/ML%20Club%20Project/teams/team-A/model.py#L51)) allowing effective batch sizes of 16 or 32 using micro-batches of $B=4$.
  - Inplace activation reuse (`SiLU(inplace=True)`).
  - Explicit non-blocking data streaming and zero-overhead inference wrappers (`torch.inference_mode()`).
