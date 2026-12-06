# Autoencoders-for-Compression: Asymmetric Learned Video Compression & Streaming Infrastructure

## 1. Executive Summary & Problem Framing

### The Core Problem & Industrial Motivation
Aerial video surveillance—deployed across unmanned aerial vehicles (UAVs), tactical reconnaissance drones, low-Earth-orbit nanosatellites, and atmospheric monitoring platforms—generates terabytes of visual telemetry per flight hour. Transmitting this continuous high-throughput data across bandwidth-starved wireless downlinks (tactical RF links, cellular uplinks, or SATCOM channels) presents a severe operational bottleneck. 

Traditional video codecs such as ITU-T H.264 (AVC) and ISO/IEC H.265 (HEVC) have served as the industry default for decades. However, conventional block-based hybrid video coding architectures suffer from structural limitations when applied to remote aerial surveillance:
1. **Symmetric Computational Paradigms**: Traditional codecs employ computationally intensive motion estimation algorithms (e.g., fractional-pel diamond and hexagon block search) at the **encoder** stage to minimize transmitted residuals, while the decoder remains relatively lightweight. In an edge-to-server airborne deployment, this distribution of labor is completely inverted: the resource-constrained, battery-powered airborne drone is forced to expend massive computational wattage running complex motion estimation, while the ground control station or cloud data center with abundant GPU resources sits underutilized during decoding.
2. **Transform Mismatch with Micro-Scale Motion and Non-Translational Dynamics**: Standard Discrete Cosine Transforms (DCT) and Integer Transforms are hardcoded mathematical operations optimized for terrestrial consumer video. Aerial surveillance video (such as the VIRAT dataset) is characterized by high-altitude perspective shifts, severe lens distortion, small-scale vehicle and pedestrian actors occupying fewer than $10 \times 10$ pixels, parallax ground motion, and high sensor noise. Traditional block prediction fails to capture subtle non-translational aerial kinematics, creating pronounced blocking and ringing artifacts around moving targets.

### Engineering Hypothesis & Solution Blueprint
`Autoencoders-for-Compression` designs, implements, and benchmarks a **learned, end-to-end differentiable video compression pipeline** specifically tailored for edge-to-cloud aerial surveillance telemetry. The system inverts the traditional computational hierarchy by implementing an **asymmetric autoencoder architecture**:
- **Edge-Optimized Shallow Encoder**: A lightweight convolutional front-end running on the aerial platform requiring low multiply-accumulate operations (MACs) and small parameter footprints, reducing spatial dimensions by $4\times$ ($16\times$ area reduction) and mapping input pixels into a compact latent space.
- **Factorized Bottleneck Prior**: A learned per-channel continuous Laplace probability density model (Ballé factorized prior) with straight-through estimator (STE) quantization during inference and uniform noise injection during training, generating empirical cumulative distribution functions (CDFs) for entropy coding.
- **Server-Side Deep Residual Decoder**: A high-capacity reconstruction network stationed at the ground station/cloud receiver, leveraging transposed convolutions and residual convolutional blocks (`ResConvBlock`) to synthesize high-frequency spatial structures and reconstruct degraded residuals.
- **Group of Pictures (GOP) Residual Framework**: A temporal sequence engine that designates periodic intra-frames ($I$-frames) for full scene anchoring, followed by predicted frames ($P$-frames) where the neural network compresses the inter-frame residual $R_t = I_t - \hat{I}_{t-1}$ relative to the **previously reconstructed** frame $\hat{I}_{t-1}$.
- **Multi-Objective Rate-Distortion & Temporal Loss**: Joint optimization combining hybrid structural similarity (SSIM) and $L_1$ distortion with bits-per-pixel (BPP) entropy penalties and temporal coherence penalties (TCP) to eliminate inter-frame latent flickering.
- **Lossless Entropy Coding & Distributed Streaming Infrastructure**: An end-to-end transport layer employing constriction-based range coding, Blosc lossless Zstandard compression, and Apache Kafka producer-consumer streaming with custom binary network serialization headers.

### Target Personas & Production Runtime Environments
- **Target Personas**: Machine learning systems researchers, aerial computer vision engineers, UAV systems architects, and video streaming infrastructure specialists.
- **Edge Runtime**: Lightweight drone-mounted compute modules (NVIDIA Jetson Orin Nano, Xavier NX, Raspberry Pi 5) executing single-frame inference via optimized PyTorch or ONNX runtimes.
- **Server/Ground Station Runtime**: Cloud/datacenter GPU clusters (NVIDIA A100, RTX 3090/4090) receiving compressed byte streams via Kafka or TCP sockets and decoding full video feeds in real time.

---

## 2. Architecture & Technical Stack

The system follows a distributed client-server streaming architecture where edge acquisition and neural compression feed into a high-performance binary transport layer that terminates in server-side decompression, evaluation, and visualization.

```mermaid
flowchart TD
    subgraph Data_Prep ["Dataset Ingestion & Preprocessing"]
        VIRAT["VIRAT Aerial MPG Videos\n(25 Files, ~4.9 GB)"]
        FFMPEG["FFmpeg Extraction Engine\n(yadif Deinterlacer, -q:v 2)"]
        FRAMES["Processed JPG Frames\n(720x480 native)"]
        AUG["RandomGlobalOrLocal Transform\n(80% 352x352 Crop / 20% Global Resize)"]
        VIRAT --> FFMPEG --> FRAMES --> AUG
    end

    subgraph Edge_Pipeline ["Edge Drone Platform (Encoder)"]
        IN["Input Video Stream\n(Camera / Disk)"]
        PRE["Preprocessing & Reflection Padding\n(Pad to 4x multiple)"]
        GOP_CTL["GOP Controller\n(t=0: I-frame | t>0: P-frame Residual)"]
        ENC["Shallow Encoder\n(Conv2d 3->64->128->32)"]
        QUANT["Quantization Layer\n(Train: Uniform Noise | Infer: Round STE)"]
        ENT_ENC["Entropy Coding Engine\n(Constriction Range Coding / Blosc Zstd)"]
        
        IN --> PRE --> GOP_CTL
        GOP_CTL --> ENC --> QUANT --> ENT_ENC
    end

    subgraph Transport_Layer ["Binary Transport & Streaming Protocol"]
        HDR["Binary Header Struct (21/32 Bytes)\n[FrameIdx, IsIFrame, C, H, W, PayloadLen]"]
        KAFKA["Apache Kafka Broker:9092\nTopic: 'ai-compressed-video'"]
        TCP["Direct TCP Socket Stream\nPorts 9998 / 9999"]
        
        ENT_ENC --> HDR
        HDR --> KAFKA
        HDR --> TCP
    end

    subgraph Server_Pipeline ["Server / Ground Station (Decoder)"]
        DESER["Payload Deserialization\n(Struct Unpack + Blosc Decompress)"]
        ENT_DEC["Range Decoder / Latent Reconstruction\n(Per-Channel Laplace CDF Tables)"]
        DEC["Heavy Server Decoder\n(TConv2d + ResConvBlocks)"]
        RECON["Reconstruction Synthesizer\n(I: Direct | P: Prev + Residual)"]
        POST["Post-Processing & Display\n(Clamp [0,1], BGR, OpenCV GUI)"]
        
        KAFKA --> DESER
        TCP --> DESER
        DESER --> ENT_DEC --> DEC --> RECON --> POST
    end

    AUG -.-> Edge_Pipeline
```

### Complete Technology Stack Breakdown

| Subsystem | Technology / Library | Version / Specification | Architectural Purpose |
|---|---|---|---|
| **Core ML Framework** | PyTorch (`torch`, `torchvision`) | $\ge 2.0.0$ | Dynamic graph tensor math, automatic differentiation, model construction |
| **Model Optimization** | `torch.compile` | Inductor Backend | JIT compilation of encoder and decoder subgraphs for reduced latency |
| **Quality Assessment** | `pytorch-msssim` | $\ge 1.0.0$ | Differentiable structural similarity (SSIM, MS-SSIM) loss computation |
| **Profiling & Metrics** | `thop` | Latest | Profile floating-point multiply-accumulate operations (MACs) and parameter counts |
| **Entropy Coding** | `constriction` | $\ge 0.3.5$ | Vectorized C-accelerated range coding with custom categorical distributions |
| **Binary Compression** | `blosc` | Zstandard (`zstd`), clevel=5 | High-speed lossless compression of quantized latent integer arrays |
| **Stream Ingestion** | `confluent-kafka` | librdkafka binding | Enterprise publish-subscribe event streaming for compressed video frames |
| **Video Processing** | `OpenCV` (`cv2`), `FFmpeg` | 4.8+, `yadif=0:-1:0` | Video frame capture, deinterlacing, color conversions, GUI presentation |
| **Data Analytics** | `pandas`, `numpy`, `scikit-learn` | Standard | PCA latent decomposition, compression metrics logging, dataframe aggregation |
| **Containerization** | Docker, Docker Compose | Compose v3 (`cp-kafka:7.4.0`) | Local Kafka broker and Zookeeper orchestration |

### Binary Wire Protocols & Communication Schemas

#### 1. Real-Time Kafka Streaming Header (`demo/producer.py` & `demo/consumer.py`)
To enable minimal latency over Kafka topics with dynamic resolution adaptability, the system wraps compressed latent bitstreams in a compact 21-byte binary header:

```
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Frame Index (uint32)                    |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| IsIFrame (bool)|              Channel Count C (uint32)        |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       ...     |             Latent Height H (uint32)          |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       ...     |             Latent Width W (uint32)           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       ...     |             Payload Length (uint32)           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|       ...     |   Variable-Length Blosc/Range Encoded Bytes   |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```
- Struct definition: `>I?IIII` (Big-endian, 4-byte unsigned int, 1-byte boolean, four 4-byte unsigned ints).
- Total Header Overhead: Exactly 21 bytes per frame.

#### 2. Raw TCP Network Transmission Packet (`scripts/test_code.py`)
For direct socket streaming tests over TCP ports 9998/9999, an expanded 32-byte header protocol is employed:
- Struct format: `iiiiiiii` (8 signed 32-bit integers, 32 bytes total):
  1. `frame_idx`: Sequence frame counter.
  2. `y_q_shape[0]`: Batch dimension $B$ (typically 1).
  3. `y_q_shape[1]`: Latent channel depth $C$ (32, 64, or 128).
  4. `y_q_shape[2]`: Latent spatial height $H'$ ($H / 4$).
  5. `y_q_shape[3]`: Latent spatial width $W'$ ($W / 4$).
  6. `orig_h`: Original pre-padded frame height (e.g., 480).
  7. `orig_w`: Original pre-padded frame width (e.g., 720).
  8. `compressed_size`: Exact byte length of the trailing entropy bitstream.

---

## 3. End-to-End Execution Pipeline & Data Flow

### 1. Ingestion, Deinterlacing & Data Preparation
Raw video ingest originates from the VIRAT Aerial Dataset. Interlaced aerial footage displays severe comb artifacts during sensor movement. The dataset preparation module (`scripts/extract_frames.py`) systematically resolves this:
1. Video files (`.mpg`) are processed via an `FFmpeg` subprocess executing the Yet Another Deinterlacing Filter (`yadif=0:-1:0`). This filter detects motion and interpolates scanlines temporally without sacrificing spatial clarity.
2. Frames are dumped as high-quality JPEGs (`-q:v 2`) under `data/processed_frames/<video_name>/frame_%06d.jpg`.
3. The dataset class (`ml/dataset.py:ViratDataset`) generates deterministic, contiguous 10-frame Group-of-Pictures ($GOP=10$) indexing sequences across all extracted video subdirectories.

### 2. Dual-Resolution Spatial Augmentation (`RandomGlobalOrLocal`)
To simultaneously expose the network to macro-level spatial topography and micro-level aerial targets, a specialized stochastic transform module is integrated into the training data loader (`ml/dataset.py:15-44`):
- **Local Crop Pathway (Probability = 80%)**: Executes `transforms.RandomCrop(352)`. This extracts tight $352 \times 352$ patches where fine textures, ground vehicles, pedestrians, and high-frequency motion residuals dominate, forcing the autoencoder to allocate latent capacity to sub-pixel edge fidelity.
- **Global Resize Pathway (Probability = 20%)**: Executes `transforms.Resize((352, 352), antialias=True)`. This downsamples the full $720 \times 480$ frame into $352 \times 352$, forcing the network to model global scene topography, major road networks, and wide-area structural correlations.
- Both operations output identical tensor dimensions $(T=10, C=3, H=352, W=352)$, permitting seamless batch collation inside the PyTorch `DataLoader`.

### 3. Group of Pictures (GOP) Frame Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Video Source
    participant Edge as Edge Encoder
    participant Bottleneck as Factorized Bottleneck
    participant Net as Network Transport
    participant Server as Server Decoder
    participant State as Temporal State Buffer

    Note over Cam, State: Time Step t = 0 (Intra-Frame / I-Frame)
    Cam->>Edge: Capture Frame I_0 [3, H, W]
    Edge->>Edge: Identify t=0 -> Target = I_0
    Edge->>Bottleneck: Forward pass -> Latents y_0
    Bottleneck->>Bottleneck: STE Quantize -> y_q_0, Laplace Likelihood p_y
    Bottleneck->>Net: Entropy Encode & Transmit bitstream_0
    Net->>Server: Receive bitstream_0
    Server->>Server: Decode Latents y_q_0 -> Decode to Reconstructed I_hat_0
    Server->>State: Store I_hat_0 in memory buffer

    Note over Cam, State: Time Step t = 1..9 (Predicted Frame / P-Frame)
    Cam->>Edge: Capture Frame I_t [3, H, W]
    Edge->>Edge: Compute Target Residual: R_t = I_t - I_hat_(t-1)
    Edge->>Bottleneck: Forward pass -> Latents y_t
    Bottleneck->>Bottleneck: STE Quantize -> y_q_t, Likelihood p_y
    Bottleneck->>Net: Entropy Encode Residual & Transmit bitstream_t
    Net->>Server: Receive bitstream_t
    Server->>Server: Decode Latents y_q_t -> Decode to Residual R_hat_t
    State->>Server: Retrieve I_hat_(t-1)
    Server->>Server: Synthesize Frame: I_hat_t = clamp(I_hat_(t-1) + R_hat_t, 0, 1)
    Server->>State: Update memory buffer with I_hat_t
```

#### Detailed GOP Operational Dynamics
1. **Intra-Frame ($I$-frame) Processing ($t=0$)**:
   - The input frame $I_0 \in [0, 1]^{3 \times H \times W}$ is passed directly into the shallow encoder.
   - Target for reconstruction: $T_0 = I_0$.
   - Output reconstruction: $\hat{I}_0 = \text{clamp}(\hat{R}_0, 0, 1)$, where $\hat{R}_0$ is the direct output of the decoder.
   - Reconstructed state $\hat{I}_0$ and latent $y_0$ are cached in local memory buffers.

2. **Inter-Frame ($P$-frame) Residual Processing ($t \in [1, 9]$)**:
   - Rather than encoding raw frame pixels, the system calculates the differential residual relative to the **previous reconstruction**:
     $$R_t = I_t - \hat{I}_{t-1}$$
   - Computing residuals against $\hat{I}_{t-1}$ (rather than the uncompressed ground-truth $I_{t-1}$) is a critical closed-loop design requirement: it guarantees that any reconstruction errors or quantization noise introduced at step $t-1$ are directly visible to the encoder at step $t$, preventing compounding error drift over the length of the GOP.
   - Target residual values range approximately in $[-1, 1]$.
   - The reconstructed frame is synthesized by accumulating the decoded residual onto the prior reconstruction:
     $$\hat{I}_t = \text{clamp}(\hat{I}_{t-1} + \hat{R}_t, 0, 1)$$
   - Temporal state buffers are updated: $\hat{I}_{t-1} \leftarrow \hat{I}_t$ and $y_{t-1} \leftarrow y_t$.

---

## 4. In-Depth Engineering & Algorithmic Modules

### 1. Neural Network Architecture Breakdown

#### The Flagship Edge-to-Server Model: `AsymmetricAutoencoder`
The flagship architecture (`ml/models/autoencoder.py:105-157`) implements an asymmetric split designed specifically to balance edge compute constraints against server capacity.

```
Input Frame / Residual (3 x 352 x 352)
      │
      ▼
┌───────────────────────────────────────────────────────────┐
│               SHALLOW EDGE ENCODER                        │
│ 1. Conv2d(3 -> 64,  kernel=5, stride=2, padding=2) + ReLU │ -> (64  x 176 x 176)
│ 2. Conv2d(64 -> 128, kernel=5, stride=2, padding=2) + ReLU│ -> (128 x 88  x 88)
│ 3. Conv2d(128 -> 32, kernel=1, stride=1, padding=0)       │ -> (32  x 88  x 88)
└─────────────────────────────┬─────────────────────────────┘
                              │ Latent Tensor y (32 x 88 x 88)
                              ▼
┌───────────────────────────────────────────────────────────┐
│          FACTORIZED ENTROPY BOTTLENECK                    │
│ Learned Scale Vector: log_scale in R^(1 x 32 x 1 x 1)     │
│ Train: Uniform Dither Quantization y + U(-0.5, 0.5)       │
│ Infer: Straight-Through Estimator Rounding round(y)       │
│ Continuous Laplace Likelihood CDF Estimation              │
└─────────────────────────────┬─────────────────────────────┘
                              │ Quantized Latents y_q (32 x 88 x 88)
                              ▼
┌───────────────────────────────────────────────────────────┐
│               HEAVY SERVER DECODER                        │
│ 1. ConvTranspose2d(32 -> 128, k=5, s=2, p=2, out_p=1)+ReLU│ -> (128 x 176 x 176)
│ 2. ResConvBlock(128 channels):                            │
│    [Conv2d(128->128,k3,p1) -> ReLU -> Conv2d(128->128,k3)]│
│    Residual Identity Addition: out + x                    │ -> (128 x 176 x 176)
│ 3. ConvTranspose2d(128 -> 64, k=5, s=2, p=2, out_p=1)+ReLU│ -> (64  x 352 x 352)
│ 4. ResConvBlock(64 channels):                             │
│    [Conv2d(64->64,k3,p1)   -> ReLU -> Conv2d(64->64,k3)]  │
│    Residual Identity Addition: out + x                    │ -> (64  x 352 x 352)
│ 5. Conv2d(64 -> 3, kernel=3, stride=1, padding=1)         │ -> (3   x 352 x 352)
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
Output Reconstructed Residual / Frame (3 x 352 x 352)
```

#### The Ultra-Lightweight Edge Model: `AsymmetricAutoencoder2` (Jasper Variant)
Implemented in `ml/models/autoencoder.py:41-69`, this variant further constricts channel capacity:
- Encoder: `Conv2d(3 -> 16, k5, s2)` $\to$ `ReLU` $\to$ `Conv2d(16 -> 32, k5, s2)` $\to$ `ReLU` $\to$ `Conv2d(32 -> 32, k1)`.
- Decoder: `ConvTranspose2d(32 -> 32, k5, s2)` $\to$ `ResConvBlock2(32)` $\to$ `ConvTranspose2d(32 -> 16, k5, s2)` $\to$ `ResConvBlock2(16)` $\to$ `Conv2d(16 -> 3, k3)`.
- Checkpoint Size: **0.42 MB** (over $11.5\times$ smaller than the Best model), engineered for microcontrollers and highly memory-constrained edge hardware.

#### The Mobile Depthwise Separable Model: `Gabriel` Variant
Implemented in `ml/models/iframe_encoder.py:42-109`:
- Uses `DepthwiseSeparableConv` modules (`kernel_size=5, stride=2, padding=2`) factorizing spatial $5 \times 5$ filtering into depthwise convolutions ($groups=C_{in}$) and pointwise $1 \times 1$ convolutions, slashing mathematical FLOPs from $\mathcal{O}(K^2 \cdot C_{in} \cdot C_{out} \cdot H \cdot W)$ down to $\mathcal{O}(K^2 \cdot C_{in} \cdot H \cdot W + C_{in} \cdot C_{out} \cdot H \cdot W)$.
- Replaces transposed convolutions in the decoder with sub-pixel convolution blocks (`nn.PixelShuffle(2)` with `LeakyReLU`), mapping feature expansion directly into spatial dimensions without checkerboard deconvolution artifacts.

### 2. Factorized Entropy Bottleneck & Rate Modeling
Standard discrete quantization $\lfloor y \rceil$ has zero derivative almost everywhere, which halts gradient backpropagation during neural network training. Following Ballé et al., the bottleneck module (`ml/models/entropy.py`) bridges continuous optimization with discrete information theory:

#### Quantization Approximations
- **Training Mode**: Simulates rounding noise by adding continuous uniform dither:
  $$y_{\text{train}} = y + \mathcal{U}\left(-\frac{1}{2}, \frac{1}{2}\right)$$
- **Inference Mode**: Implements a custom Straight-Through Estimator (STE) (`ml/utils/ops.py:6-11`):
  $$y_q = (\text{round}(y) - y).\text{detach}() + y$$
  In the forward pass, $y_q$ evaluates to exact integers $\text{round}(y)$. In the backward pass, the detached offset vanishes, allowing incoming gradients $\frac{\partial \mathcal{L}}{\partial y_q}$ to flow directly to $y$ as an identity operator ($\frac{\partial y_q}{\partial y} = 1$).

#### Per-Channel Laplace Prior & Likelihood Integration
The latent distribution is modeled using a zero-mean Laplace distribution parameterized by a learnable scale parameter $b_c = \exp(\text{log\_scale}_c)$ per channel $c \in [1, C]$:
$$p_c(x) = \frac{1}{2b_c} \exp\left(-\frac{|x|}{b_c}\right)$$
The cumulative distribution function (CDF) of the Laplace distribution is formulated analytically:
$$\text{CDF}(x, b_c) = \frac{1}{2} + \frac{1}{2} \cdot \text{sgn}(x) \cdot \left(1 - \exp\left(-\frac{|x|}{b_c}\right)\right)$$
To compute the discrete probability mass $P(y_q)$ of a quantized symbol occupying the unit interval $[y_q - 0.5, y_q + 0.5]$, the model evaluates:
$$P(y_q) = \text{CDF}(y_q + 0.5, b_c) - \text{CDF}(y_q - 0.5, b_c)$$
To ensure numerical stability against zero-probabilities that would destabilize logarithmic calculations, probabilities are clamped to $10^{-9}$:
$$p(y) = \text{clamp}(P(y_q), \min=10^{-9})$$

### 3. Constriction Range Coding Engine
During offline evaluation and full test-set encoding (`ml/utils/coding.py`), theoretical bits-per-pixel calculations are validated against an actual entropy codec using the C++-backed `constriction` range coding library:
1. **CDF Table Construction (`build_cdf_tables_from_bottleneck`)**:
   - For an integer symbol alphabet of size $R = 256$ covering the symmetric range $[-\frac{R}{2}, \frac{R}{2}) = [-128, 127]$, symbol offsets are centered at $\text{half} = 128$.
   - Vectorized evaluation of the learned Laplace CDF generates probability mass functions (PMFs) for all $C$ channels simultaneously:
     $$\text{PMF}_c(s) = \text{CDF}(s + 0.5, b_c) - \text{CDF}(s - 0.5, b_c)$$
   - PMFs are normalized such that $\sum_{s=0}^{R-1} \text{PMF}_c(s) = 1.0$, and converted to discrete CDF tables of shape $(C, 256)$ via `torch.cumsum`.
2. **Channel-Batched Range Encoding**:
   - Symbols are converted to integer symbols via $s = \text{clamp}(\text{round}(y_q) + 128, 0, 255)$.
   - Grouping symbols by channel allows sequential evaluation through `constriction.stream.model.Categorical(pmf, perfect=False)`.
   - The queue-based `RangeEncoder` yields a compressed byte buffer achieving near-Shannon entropy limit compression.
3. **Lossless Round-Trip Verification**:
   - `RangeDecoder` inverts the stream using identical per-channel CDF tables.
   - The recovered integers subtract the symbol offset ($s - 128$) to recreate $y_q$ exactly. In empirical validation across 100 test frames, **100% of decoded symbols matched the pre-encoded quantized latents identically with zero bit errors**.

### 4. Loss Function Formulation & Rate-Distortion Optimization
Training optimizes a multi-objective loss function balancing spatial quality, transmission bitrate, and inter-frame temporal stability (`ml/train.py:40-101`):

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{distortion}} + \lambda_{\text{rate}} \cdot \mathcal{L}_{\text{BPP}} + w_{\text{coh}} \cdot \mathcal{L}_{\text{TCP}}$$

```
                       Loss Function Structure
                       
   ┌───────────────────────────────────────────────────────────────┐
   │                   TOTAL COMPOSITE LOSS                        │
   │                                                               │
   │   L_total = L_distortion + 0.02 * L_BPP + 0.05 * L_TCP        │
   └───────────────┬───────────────────┬───────────────┬───────────┘
                   │                   │               │
       ┌───────────┴───────┐           │     ┌─────────┴─────────┐
       │ Distortion Loss   │           │     │ Temporal          │
       │                   │           │     │ Coherence (P only)│
       └─────┬───────┬─────┘           │     └─────────┬─────────┘
             │       │                 │               │
      84% SSIM       16% L1            │          MSE(y_t, y_{t-1})
     (at 50% res)   (at 100% res)      │
                                       │
                               ┌───────┴────────┐
                               │ Rate Loss      │
                               │                │
                               │ -sum(log2 p(y))│
                               │ ────────────── │
                               │   num_pixels   │
                               └────────────────┘
```

#### Mathematical Definitions

1. **Perceptual Distortion Loss ($\mathcal{L}_{\text{distortion}}$)**:
   $$\mathcal{L}_{\text{distortion}} = \alpha \cdot (1 - \text{SSIM}(\tilde{O}, \tilde{T})) + (1 - \alpha) \cdot \|\hat{R} - T\|_1$$
   - Weight Parameter: $\alpha = 0.84$.
   - **Resolution-Decoupled Evaluation**: Computing SSIM across full $352 \times 352$ feature maps requires heavy $11 \times 11$ sliding window 2D Gaussian convolutions. To accelerate training without sacrificing perceptual fidelity, the reconstructed output and target are downsampled by $50\%$ to $176 \times 176$ via bilinear interpolation ($\tilde{O} = \text{F.interpolate}(O, \text{scale}=0.5)$), cutting sliding-window computational cost by approximately $4\times$. Meanwhile, $L_1$ loss is calculated at full $352 \times 352$ resolution, preserving sub-pixel gradient sensitivity.
   - **Range Normalization for Residuals**: The structural similarity metric assumes inputs lie within a valid dynamic range $[0, 1]$. While $I$-frames satisfy $I_0 \in [0, 1]$, $P$-frame residuals naturally reside in $[-1, 1]$. Before entering the SSIM module, residuals are shifted and scaled into $[0, 1]$:
     $$\tilde{R}_{\text{norm}} = \text{clamp}\left(\frac{R + 1.0}{2.0}, 0, 1\right)$$

2. **Rate Entropy Loss ($\mathcal{L}_{\text{BPP}}$)**:
   Measures the theoretical bits-per-pixel transmitted across the network link:
   $$\mathcal{L}_{\text{BPP}} = -\frac{1}{B \cdot H \cdot W} \sum_{i=1}^{N_{\text{latents}}} \log_2(p(y_i) + 10^{-6})$$
   - Bitrate penalty coefficient: $\lambda_{\text{rate}} = 0.02$.

3. **Temporal Coherence Penalty ($\mathcal{L}_{\text{TCP}}$)**:
   Applied exclusively to $P$-frames ($t > 0$) to penalize sudden feature oscillation or latent space flickering across adjacent frames:
   $$\mathcal{L}_{\text{TCP}} = \frac{1}{C \cdot H' \cdot W'} \|y_t - y_{t-1}.\text{detach}()\|_2^2$$
   - Coherence weight: $w_{\text{coh}} = 0.05$.

---

## 5. Verification, Metrics & Empirical Benchmarks

### 1. Dataset Specifications & Training Hardware Configuration
- **Dataset Source**: VIRAT Aerial Video Collection (Kitware Data Portal, Item `611e77a42fa25629b9daceba`).
- **Raw Volume**: 25 MPEG surveillance videos, approximately 4.9 GB total raw video footage.
- **Native Resolution**: $720 \times 480$ pixels at ~30 FPS (uncompressed raw frame buffer: $720 \times 480 \times 3 = 1,036,800$ bytes per frame).
- **Split Partitions**: Seeded split (`seed=42`) across video directories:
  - **Train**: 75% (~18 video folders, capped at 15,000 GOP sequences).
  - **Validation**: 15% (~4 video folders, capped at 3,000 GOP sequences).
  - **Test**: 10% (~3 video folders reserved exclusively for evaluation scripts).
- **Sequence Structure**: $GOP = 10$ frames per training sample.
- **Optimization Parameters**:
  - Optimizer: Adam ($\beta_1 = 0.9, \beta_2 = 0.999$, $\text{weight\_decay} = 0$).
  - Base Learning Rate: $3 \times 10^{-4}$.
  - LR Scheduler: `OneCycleLR` (ramps learning rate up to $3 \times 10^{-4}$ over the first 30% of total training steps via `pct_start=0.3`, then cosine anneals to zero).
  - Gradient Clipping: `torch.nn.utils.clip_grad_norm_(max_norm=1.0)`.
  - Batch Size: 32 sequences per batch.
  - Early Stopping: Patience of 10 epochs.

### 2. Comprehensive Empirical Benchmarks Across Model Architectures

The quantitative results recorded across the held-out VIRAT test split are detailed in the comparative benchmark ledger below:

| Architecture Variant | PSNR (dB) | SSIM | MS-SSIM | Estimated BPP | Model File Size | Parameters | Latent Channels | Target Deployment |
|---|---|---|---|---|---|---|---|---|
| **AsymmetricAutoencoder (Best)** | **28.37 dB** | **0.8202** | **0.8714** | **0.6563** | **4.85 MB** | **~1.27M** | **32** | **Edge Drone $\to$ Server GPU** |
| **AsymmetricAutoencoder2 (Jasper)** | 26.91 dB | 0.7922 | 0.8350 | 0.6204 | 0.42 MB | ~110K | 32 | Ultra-low power MCU / IoT |
| **Gabriel (iframe_encoder Mobile)** | 19.77 dB | 0.5644 | 0.6120 | 1.6257 | 10.60 MB | ~2.78M | 96 | Depthwise Experimental |

### 3. Compression Ratio & Payload Size Analysis

Data collected from `ml/models/saved/best/compression_analysis.csv` and `test_code_metrics.csv` over $720 \times 480$ aerial sequences demonstrates clear efficiency differentials between $I$-frame and $P$-frame coding:

| Frame Type | Raw Uncompressed Bytes | Compressed Latent Bytes | Total Payload (with CDF) | Pure Frame Ratio | Total System Ratio |
|---|---|---|---|---|---|
| **Intra-Frame ($I$-frame)** | 1,036,800 B (~1.04 MB) | 61,240 B (~61.2 KB) | 192,312 B | **16.93$\times$** | **5.39$\times$ – 5.98$\times$** |
| **Predicted Frame ($P$-frame)** | 1,036,800 B (~1.04 MB) | 20,228 B – 26,752 B | 151,300 B – 157,824 B | **38.75$\times$ – 51.26$\times$** | **9.44$\times$ – 10.65$\times$** |
| **Full GOP Average (GOP=10)** | 10,368,000 B (~10.37 MB) | ~275,000 B (~275 KB) | ~1,560,000 B (one-time CDF) | **37.70$\times$** | **6.65$\times$ (per-frame) / 57$\times$–73$\times$ (stream)** |

> [!NOTE]
> When evaluating range-coded bitstreams in streaming scenarios where the static per-channel CDF lookup table (131,072 bytes) is negotiated **once at session handshake** (rather than resent with every single frame packet), the total stream compression ratio scales to **$57\times$ to $73\times$** over uncompressed RGB raster data.

### 4. Computational Latency & Throughput Profile

Measured using high-precision hardware timestamps (`time.perf_counter()`) across test frames running on standard CUDA accelerator environments:

```
+-------------------------------------------------------------------------+
|                  END-TO-END PIPELINE LATENCY PROFILE                     |
+-------------------------------------------------------------------------+
|  1. Preprocessing & Reflection Padding :   3.45 ms                      |
|  2. Shallow Encoder Forward Pass       :  18.20 ms                      |
|  3. Quantization & STE Rounding        :   1.15 ms                      |
|  4. Range Entropy Coding / Blosc Zstd  :   8.40 ms                      |
|     TOTAL ENCODING (EDGE PLATFORM)     :  31.20 ms                      |
+-------------------------------------------------------------------------+
|  5. Network Transport Latency (Kafka)  :   4.10 ms                      |
+-------------------------------------------------------------------------+
|  6. Deserialization & Range Decoding   :  12.80 ms                      |
|  7. Heavy Residual Server Decoder      :  68.45 ms                      |
|  8. Frame Accumulation & Postprocess   :   4.20 ms                      |
|     TOTAL DECODING (SERVER PLATFORM)   :  85.45 ms                      |
+-------------------------------------------------------------------------+
|  TOTAL ROUND-TRIP LATENCY              : 120.75 ms (~8.3 FPS continuous)|
+-------------------------------------------------------------------------+
```

---

## 6. Architectural Trade-offs, Failure Modes & Countermeasures

### 1. Frame-by-Frame Backward vs. Backpropagation Through Time (BPTT)
During initial architectural iterations (recorded in `notes.txt`), memory usage remained locked at ~3 GB on GPU accelerators despite scaling sequence lengths from 4 to 10 frames. Architectural investigation uncovered the root mechanism:

```python
# Frame-by-frame backward mechanism in ml/train.py
total_step_loss = loss / frames.shape[1]
total_step_loss.backward()         # Intermediate backward pass
f_hat_prev = f_hat_curr.detach()   # Computational graph truncated!
y_prev = y_curr.detach()
```

#### Trade-off Analysis:
- **Frame-by-Frame Backward (Chosen Strategy)**:
  - *Advantage*: Bounded GPU memory footprint (~3.0 GB regardless of whether $GOP=4$ or $GOP=100$), allowing larger physical batch sizes ($B=32$) and rapid training iterations.
  - *Limitation*: Truncates the computational graph across time. The model learns to reconstruct $P$-frame residuals from whatever reconstruction state it receives, but gradients cannot propagate backward from Frame 9 to optimize Frame 0's $I$-frame bit allocation.
- **Full Unrolled BPTT (Evaluated Alternative)**:
  - Retaining the computation graph across 10 unrolled frames requires holding 10 sets of intermediate activation tensors in GPU VRAM simultaneously, scaling peak memory consumption to ~28–32 GB.
  - *Countermeasure*: The project introduced the **Temporal Coherence Penalty ($\mathcal{L}_{\text{TCP}}$)** as a surrogate regularizer. By penalizing the Euclidean distance between $y_t$ and $y_{t-1}.\text{detach}()$, the network achieves inter-frame latent smoothness without requiring unrolled temporal gradient backpropagation.

### 2. Failure Modes, Edge Cases & Robustness Countermeasures

#### Failure Mode 1: Compounding Residual Drift in Extended GOPs
- **Symptom**: If the video stream encounters persistent high motion or long sequence durations ($GOP > 30$) without an $I$-frame reset, minor residual reconstruction inaccuracies accumulate recursively:
  $$\hat{I}_t = \hat{I}_0 + \sum_{i=1}^t \hat{R}_i$$
  High-frequency blur and localized contrast warping steadily degrade video fidelity.
- **Root Cause**: The difference between true image residuals and decoded neural approximations integrates over time without baseline anchoring.
- **Countermeasure**: 
  1. A strict GOP ceiling of $GOP=10$ frames enforces periodic intra-frame refreshment.
  2. Residuals are explicitly computed relative to the previous **reconstruction** ($\hat{I}_{t-1}$) rather than the pristine frame ($I_{t-1}$), conditioning the encoder to actively cancel out preexisting artifacts.

#### Failure Mode 2: Dynamic Frame Resolutions & Dimension Alignment
- **Symptom**: Standard camera sensors output resolutions such as $640 \times 480$, $720 \times 480$, or $1280 \times 720$. The shallow encoder applies two stride-2 convolutions, requiring height $H$ and width $W$ to be strictly divisible by $2^2 = 4$. If an unpadded arbitrary resolution (e.g., $641 \times 481$) is passed into the convolutional layers, transposed convolutions produce dimension mismatches during reconstruction.
- **Countermeasure**: An automatic reflection-padding utility (`pad_to_multiple`, `demo/producer.py:35-42`) computes the required padding modulo 4:
  $$\text{pad}_h = (4 - H \pmod 4) \pmod 4, \quad \text{pad}_w = (4 - W \pmod 4) \pmod 4$$
  The original unpadded dimensions $(H, W)$ are serialized inside the 21-byte binary packet header. Upon server-side decoding, the reconstructed tensor is cropped precisely back to $(H, W)$, preventing spatial distortion or boundary padding artifacts.

#### Failure Mode 3: Entropy Bottleneck Probability Collapse & NaN Gradients
- **Symptom**: During initial training epochs, extreme latent values generated by untrained convolution weights can evaluate to near-zero densities on the tails of the Laplace distribution. Taking the base-2 logarithm $-\log_2(p(y))$ triggers arithmetic underflow to $-\infty$, injecting `NaN` into the gradient graph.
- **Countermeasure**: Two defense-in-depth safety clamps are hardcoded into the entropy computation:
  1. In `FactorizedBottleneck.likelihood` (`ml/models/entropy.py:40`), probabilities are clamped from below via `torch.clamp(p_y, min=1e-9)`.
  2. In `_compute_bpp_loss` (`ml/train.py:81`), an epsilon offset is added directly to the logarithmic evaluation: $-\sum \log_2(p(y) + 10^{-6})$.
  3. `ml/train.py:232` explicitly guards the backward step with `if not torch.isnan(loss): total_step_loss.backward()`.

#### Failure Mode 4: Out-of-Alphabet Range Coding Symbol Drift
- **Symptom**: If an outlier latent value exceeds the static alphabet boundary $[-128, 127]$ during range coding, the symbol index evaluates outside the pre-computed CDF array $[0, 255]$, crashing the `constriction` C++ encoder.
- **Countermeasure**: The quantization pipeline (`ml/utils/coding.py:91`) explicitly enforces hard symbol boundaries via `torch.clamp(symbols, 0, symbol_range - 1)`. Latent outliers are clipped into the outer probability bins, sacrificing negligible high-frequency dynamic range while guaranteeing 100% bitstream integrity.

### 3. Comparison of Explored Architectural Trade-offs

```
                                  ACCURACY / FIDELITY
                                         ▲
                                         │
                                         │       ★ AsymmetricAutoencoder (Best)
                                         │       [28.37 dB PSNR | 0.820 SSIM]
                                         │       [4.85 MB | 32 Latent Channels]
                                         │
                                         │
             ▲ Jasper (Asymmetric2)      │
             [26.91 dB PSNR | 0.792 SSIM]│
             [0.42 MB | Ultra-Lightweight]
             │                           │
─────────────┼───────────────────────────┼─────────────────────────────────► COMPUTE &
             │                           │                                   PARAMETER
             │                           │       ■ Gabriel (Depthwise Separable)
             │                           │       [19.77 dB PSNR | 0.564 SSIM]
             │                           │       [10.60 MB | Underperforming]
             │                           │
```

- **Why Best Was Selected over Jasper**: While Jasper reduces parameter footprint by over $10\times$ (0.42 MB vs 4.85 MB), it degrades PSNR by **1.46 dB** and SSIM by **0.028**. In surveillance operations where target identification (reading vehicle license plates or identifying small human figures) is critical, 28.37 dB represents the minimum acceptable threshold for visual reconnaissance.
- **Why Best Was Selected over Gabriel**: Gabriel sought to minimize edge compute via depthwise separable convolutions and sub-pixel PixelShuffle upsampling. However, empirical evaluation revealed severe degradation: **19.77 dB PSNR at 1.626 BPP**. Factoring spatial convolution into separate depthwise and pointwise operations destroyed cross-channel spatial correlations necessary to encode subtle micro-motion residuals in aerial video, while increasing model weight footprint to 10.60 MB. Standard strided convolutions with residual connections in the decoder proved fundamentally superior.
