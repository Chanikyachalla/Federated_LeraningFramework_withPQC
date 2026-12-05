# Project Architecture — PQC-Secured Federated Learning & OptiGradTrust v4

This document provides a complete, layer-by-layer architectural walkthrough of the Post-Quantum Secure Federated Learning framework, centered on the final defense (**OptiGradTrust v4**), the 4-layer **Post-Quantum Cryptography (PQC)** pipeline, and the full **15-experiment evaluation suite**.

---

## High-Level System Architecture

```mermaid
graph TB
    subgraph ENTRY["🚀 Entry & Experiment Orchestration"]
        BC["basecode.py\nCLI Entry (--experiment 1-15, --all)"]
        EX["Experiments/experiments.py\nExperimentRunner (Exp 1-14)"]
        MS["Experiments/experiments_multiseed.py\nMultiSeedRunner & Stats (Exp 15)"]
    end

    subgraph CONFIG["⚙️ Configuration Layer"]
        CF["config.py\nFL, Dataset, Attack, PQC,\nOptiGradTrust v4 & Experiment Configs"]
    end

    subgraph DATA_MODEL["📊 Data & Model Layers"]
        DS["dataset.py\nCIFAR-10 (50k/10k)\nDirichlet Non-IID Split (alpha=1.0)"]
        MD["model.py\nCIFAR10CNN (4 ResidualBlocks)\nFull state_dict_flat Sync (incl. BN)"]
    end

    subgraph ORCHESTRATION["🔄 FL Orchestration Layer"]
        FL["federated_learning.py\nFLClient + FLServer + FederatedLearner"]
    end

    subgraph ATTACKS["💀 Threat / Attack Layer"]
        AT["Experiments/attacks.py\nModelPoisoningAttack (-10x delta)\nDataPoisoningAttack (50% label flip)"]
    end

    subgraph SECURITY["🔐 Post-Quantum Security Layer"]
        PQ["Experiments/pqc.py\n1. ML-KEM-768 (FIPS 203)\n2. HKDF-SHA256 (RFC 5869)\n3. AES-256-GCM AEAD\n4. ML-DSA-65 (FIPS 204)"]
    end

    subgraph DEFENSE["🛡️ Final Defense Layer (OptiGradTrust v4)"]
        OG["Experiments/OptiGradeTrust.py\nCosine + Self-Norm + Rotating Loss\nSign Gate + Sharpening + Adaptive EMA\nTrust-Gated Statistical Trimming"]
        DF["Experiments/defenses.py\nFedAvgDefense / KrumDefense /\nManhattanDistanceDefense"]
    end

    subgraph INFRA["🏗️ Infrastructure & Analytics"]
        CK["checkpoints/checkpoint.py\nAtomic Checkpoints + Crash Recovery"]
        MT["Experiments/metrics.py\nLive JSON Flush + Plots + Comparison"]
    end

    BC --> EX & MS
    CF --> DS & MD & AT & PQ & OG & DF & FL & CK & MT & EX & MS
    EX --> FL
    MS --> FL
    FL --> DS & MD & AT & PQ & OG & DF
    EX & MS --> CK
    EX --> MT
    DF -. "trust_manager attached" .-> OG
```

---

## Layer-by-Layer Architecture Breakdown

---

### Layer 1: Configuration Layer (`config.py`)

📍 [config.py](file:///c:/Users/chanikya/Desktop/btp/config.py)

Centralizes all hyperparameters, cryptographic selections, defense thresholds, and experiment definitions (`EXPERIMENTS` dictionary for `exp1` through `exp14`). Per-experiment runners dynamically override PQC and trust flags on the `config` module before initializing the FL server and clients.

| Category | Key Constants | Values | Purpose |
|---|---|---|---|
| **Federated Learning** | `NUM_ROUNDS`, `LOCAL_EPOCHS`, `NUM_CLIENTS`, `BATCH_SIZE`, `LEARNING_RATE`, `SERVER_LEARNING_RATE`, `WEIGHT_DECAY`, `GRAD_CLIP_NORM` | `50`, `3`, `10`, `64`, `0.01`, `1.0`, `1e-4`, `5.0` | Controls training loop, local SGD optimization, and global update scaling |
| **Dataset** | `DATASET_NAME`, `NUM_CLASSES`, `DIRICHLET_ALPHA`, `RANDOM_SEED` | `'cifar-10'`, `10`, `1.0`, `42` | Non-IID class allocation across 10 clients |
| **Attacks** | `BYZANTINE_CLIENTS`, `BYZANTINE_SCALE`, `POISON_RATIO`, `LABEL_FLIP_TYPE` | `3`, `10.0`, `0.5`, `'random'` | 30% malicious cohort; 10x inverted gradients or 50% label flips |
| **PQC** | `PQC_ENABLED`, `ML_KEM_VARIANT`, `ML_DSA_VARIANT`, `SIGN_MESSAGE`, `ENCRYPT_MESSAGE` | `True`, `'ML-KEM-768'`, `'ML-DSA-65'`, `True`, `True` | Post-quantum confidentiality, integrity, and client authentication |
| **Trust / OptiGradTrust v4** | `TRUST_WARM_UP_ROUNDS`, `TRUST_WINDOW`, `TRUST_ALPHA`, `TRUST_MIN`, `TRUST_VALIDATION_BATCHES`, `TRUST_NORM_PENALTY` | `5`, `5`, `0.2`, `0.1`, `5`, `0.5` | Base EMA trust parameters and rotating validation pool size |
| **OptiGradTrust Adaptive & v4** | `TRUST_TEMPORAL_DROP_THRESHOLD`, `TRUST_TEMPORAL_BOOST_ALPHA`, `TRUST_TEMPORAL_SIGMA_MULT`, `TRUST_SHARPEN_EXPONENT`, `TRUST_TRIM_Z_THRESHOLD`, `TRUST_TRIM_MIN_GAP`, `TRUST_TRIM_MAX_FRACTION`, `SELF_NORM_BLEND` | `0.25`, `0.60`, `2.0`, `2.5`, `1.25`, `0.05`, `0.4`, `0.5` | Sleeper-attacker detection, score sharpening, self-norm baseline, and trust-gated trimming |
| **Baselines** | `KRUM_NUM_BYZANTINE`, `KRUM_MULTI_K`, `MANHATTAN_DISTANCE_DEVIATION_FACTOR` | `1`, `5`, `2.0` | Multi-Krum (`m=5`) and L1 outlier detection thresholds |
| **Checkpointing** | `CHECKPOINT_ENABLED`, `CHECKPOINT_INTERVAL`, `CHECKPOINT_KEEP_LAST`, `RESUME_FROM_CHECKPOINT` | `True`, `5`, `3`, `True` | Crash-recovery state retention |

---

### Layer 2: Data Layer (`dataset.py`)

📍 [dataset.py](file:///c:/Users/chanikya/Desktop/btp/dataset.py)

`CIFAR10Dataset` downloads/loads CIFAR-10 (50,000 training images, 10,000 test images, 10 classes) and creates realistic non-IID client partitions:

1. **Transforms (`_download_data`)**:
   - **Train**: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip()`, `ToTensor()`, `Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))`.
   - **Test**: `ToTensor()` + same channel normalization.
2. **Non-IID Dirichlet Split (`_distribute_data`)**:
   - For each class $c \in \{0,\dots,9\}$, samples proportions $p \sim \text{Dirichlet}(\alpha \cdot \mathbf{1}_{10})$ with $\alpha = 1.0$.
   - Allocates class samples to the 10 clients according to $p$, ensuring heterogeneous class skew across clients while preserving total sample counts.
3. **DataLoaders (`get_client_dataloader`, `get_global_testloader`)**:
   - Uses `num_workers=0` (Windows-safe) and `pin_memory=(DEVICE == 'cuda')`.

---

### Layer 3: Model Layer (`model.py`)

📍 [model.py](file:///c:/Users/chanikya/Desktop/btp/model.py)

`CIFAR10CNN` is a 4-stage ResNet-style Convolutional Neural Network designed for 32×32 RGB images:

```mermaid
flowchart TD
    INPUT["Input Image\n3 x 32 x 32"] --> STEM["Stem\nConv2d(3->64, 3x3) -> BatchNorm2d -> ReLU"]
    STEM --> B1["ResidualBlock 1\n64 -> 64 (stride 1, 32x32)"]
    B1 --> B2["ResidualBlock 2\n64 -> 128 (stride 2, 16x16)\n1x1 Projection Shortcut"]
    B2 --> B3["ResidualBlock 3\n128 -> 256 (stride 2, 8x8)\n1x1 Projection Shortcut"]
    B3 --> B4["ResidualBlock 4\n256 -> 512 (stride 2, 4x4)\n1x1 Projection Shortcut"]
    B4 --> GAP["AdaptiveAvgPool2d (1x1)\n512-dim feature vector"]
    GAP --> FC1["Linear(512 -> 256) + ReLU + Dropout(0.3)"]
    FC1 --> FC2["Linear(256 -> 10)\nClass Logits"]
```

- **Weight Initialization (`_initialize_weights`)**: Kaiming He normal initialization (`fan_out`, `relu`) for `Conv2d`, constant `weight=1, bias=0` for `BatchNorm2d`, and Xavier normal initialization for `Linear` layers.
- **Full `state_dict` Synchronization (`get_state_dict_flat` / `set_state_dict_flat`)**:
  - Unlike parameter-only flattening (`get_flat_weights()`), FL aggregation in `federated_learning.py` uses `get_state_dict_flat()` and `set_state_dict_flat()`.
  - This includes **BatchNorm buffers** (`running_mean`, `running_var`, `num_batches_tracked`) in every client delta and global update, preventing divergence caused by out-of-sync activation statistics across non-IID clients.

---

### Layer 4: Threat & Attack Layer (`Experiments/attacks.py`)

📍 [Experiments/attacks.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/attacks.py) | [Experiments/experiments_multiseed.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/experiments_multiseed.py)

At initialization, `AttackManager` designates `BYZANTINE_CLIENTS = 3` out of 10 clients as adversarial. Two threat models are implemented:

1. **Byzantine Model Poisoning (`ModelPoisoningAttack`)**:
   - Operates after local training when computing the update delta:
     $$\Delta_{\text{poisoned}} = -\text{scale} \times \Delta_{\text{honest}}, \quad \text{scale} = 10.0$$
   - Reverses the gradient direction and amplifies its magnitude 10× to overwhelm naive averaging (`Exp2` collapses to 10.00% random-guess accuracy).
2. **Data Poisoning / Label Flipping (`DataPoisoningAttack`)**:
   - Operates inside `FLClient.local_train()` on each mini-batch (`poison_ratio = 0.5`):
     - **`'random'` (default in Exp 7–15)**: Corrupts 50% of labels in the malicious client's batch to a uniformly sampled wrong class.
     - **`'specific'`**: Swaps CIFAR-10 classes Cat (`3`) $\leftrightarrow$ Dog (`5`).
   - Because the attack occurs *before* training, the resulting weight delta stays close in norm to honest updates, making it stealthy against simple L1/L2 norm filters.
3. **Seed-Isolated Paired Attacks (`SeededAttackManager` in Exp 15)**:
   - Uses a dedicated local `np.random.RandomState(seed)` so paired runs (`FedAvg` vs `OptiGradTrust v4`) receive identical attacker IDs and identical batch-level label flips.

---

### Layer 5: Post-Quantum Cryptography (PQC) Layer (`Experiments/pqc.py`)

📍 [Experiments/pqc.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/pqc.py) | [Experiments/pqc_simulation.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/pqc_simulation.py)

Because gradient updates can leak sensitive local training samples (gradient inversion) and are exposed to network-level interception, replay, or forgery by classical and quantum adversaries, every client-to-server update passes through a **4-stage NIST-aligned hybrid PQC pipeline**.

```mermaid
sequenceDiagram
    autonumber
    participant C as FLClient (Signer / Sender)
    participant S as FLServer (KEM Holder / Verifier)

    Note over S: Startup: generate ML-KEM-768 keypair (pub 1,184 B, sec 2,400 B)
    Note over C: Startup: generate ML-DSA-65 keypair (pub 1,952 B, sec 4,032 B)
    C->>S: Register client ML-DSA-65 public key
    S->>C: Distribute server ML-KEM-768 public key

    rect rgb(28, 35, 58)
    Note over C,S: Per-Round Authenticated & Encrypted Update Flow
    C->>C: 1. Serialize tensor delta -> bytes (pickle numpy float32)
    C->>C: 2. ML-KEM-768 encapsulate(server_kem_pub) -> (kem_ct 1,088 B, shared_secret 32 B)
    C->>C: 3. HKDF-SHA256(shared_secret, info="FL-ML-KEM-AES256GCM") -> aes_key (32 B)
    C->>C: 4. Build AAD = client_id (4B BE) || round_num (4B BE)
    C->>C: 5. AES-256-GCM encrypt(update_bytes, aes_key, nonce 12 B, AAD) -> ct + 16 B tag
    C->>C: 6. Build bound_msg = client_id || round_num || kem_ct || nonce || ct
    C->>C: 7. ML-DSA-65 sign(bound_msg) -> signature (~2,420 B)
    C->>S: Send EncryptedUpdate packet

    Note over S: Fail-Fast Verification Before Decryption
    S->>S: 8. Reconstruct bound_msg & verify ML-DSA-65 sig with registered client_pub_key
    alt Signature Invalid
        S--xS: Drop update immediately (no KEM/AES compute wasted)
    else Signature Valid
        S->>S: 9. ML-KEM-768 decapsulate(kem_ct) -> shared_secret (32 B)
        S->>S: 10. HKDF-SHA256(shared_secret, info="FL-ML-KEM-AES256GCM") -> aes_key
        S->>S: 11. AES-256-GCM decrypt(nonce, ct, aes_key, AAD) -> update_bytes
        S->>S: 12. Deserialize bytes -> float32 torch.Tensor
    end
    end
```

#### Cryptographic Stages Explained

1. **Stage 1 — ML-KEM-768 Key Encapsulation (FIPS 203, NIST Level 3)**
   - **Hardness**: Module Learning With Errors (MLWE).
   - **Startup**: `FLServer` calls `generate_kem_keypair()`, creating a `1,184 B` public key and `2,400 B` secret key.
   - **Per-Update Forward Secrecy**: On *every* update in *every* round, each `FLClient` runs `encapsulate(server_kem_pub_key)` to mint a fresh 32-byte `shared_secret` and a `1,088 B` `kem_ciphertext`. Even if a long-term key were compromised later, past update keys cannot be reconstructed without solving per-session KEM ciphertexts.

2. **Stage 2 — HKDF-SHA256 Key Derivation (RFC 5869 / NIST SP 800-227 §7)**
   - `_derive_aes_key(shared_secret, info=b"FL-ML-KEM-AES256GCM")` extracts and expands the raw 32-byte KEM output into a uniform 256-bit symmetric key bound to the protocol domain separator (`FL-ML-KEM-AES256GCM`).
   - Uses `cryptography`'s `HKDF`, with an automatic pure-Python RFC 5869 HMAC-SHA256 fallback if `cryptography` is unavailable.

3. **Stage 3 — AES-256-GCM Authenticated Encryption (AEAD)**
   - `encrypt_update()` generates a fresh 96-bit random `nonce` (`os.urandom(12)`) and encrypts the serialized update tensor alongside Associated Authenticated Data:
     $$\text{AAD} = \text{client\_id}_{\text{4B BE}} \parallel \text{round\_num}_{\text{4B BE}}$$
   - AES-GCM appends a 128-bit integrity tag covering both ciphertext and AAD. Any bit-flip, ciphertext substitution, round replay, or cross-client packet swap triggers `InvalidTag` on `decrypt_update()` and drops the packet.

4. **Stage 4 — ML-DSA-65 Digital Signatures (FIPS 204, NIST Level 3)**
   - **Hardness**: Module-LWE + Module-SIS.
   - **Bound Payload**: Each client signs the entire canonical context via `EncryptedUpdate.build_bound_message()`:
     $$\text{bound\_msg} = \text{client\_id}_{\text{4B BE}} \parallel \text{round\_num}_{\text{4B BE}} \parallel \text{kem\_ct} \parallel \text{nonce} \parallel \text{encrypted\_update}$$
   - **Fail-Fast Server Processing**: `FLServer.verify_and_decrypt_updates()` verifies the ML-DSA-65 signature (`~2,420 B`) *before* executing KEM decapsulation or AES decryption, preventing CPU exhaustion from forged packets.

5. **Wire Container (`EncryptedUpdate`) & Validation (`pqc_simulation.py`)**:
   - `EncryptedUpdate` encapsulates `client_id`, `round_num`, `kem_ciphertext`, `nonce`, `encrypted_update`, `signature`, and `timestamp`.
   - When `liboqs-python` is unavailable, `PostQuantumCrypto` logs a warning and degrades to deterministic mock key/signature sizes so FL logic remains testable (explicitly non-secure).
   - `Experiments/pqc_simulation.py` independently verifies 7 network/cryptographic attacks: brute-force key recovery, MITM eavesdropping, KEM ciphertext substitution, payload bit-flip tampering, signature forgery, round replay, and AAD context mismatch.

> [!IMPORTANT]
> **Why PQC Alone Is Not Enough**: PQC protects the **communication channel** (confidentiality, integrity, authenticity, replay resistance). However, an *authenticated* compromised client holds valid ML-DSA keys and can still sign and encrypt a poisoned gradient (`Exp2` = 10.00%, `Exp7` = 84.48%). Detecting and neutralizing malicious content after decryption requires the **OptiGradTrust v4** defense layer.

---

### Layer 6: Final Defense Layer — OptiGradTrust v4 (`Experiments/OptiGradeTrust.py`) & Aggregation (`Experiments/defenses.py`)

📍 [Experiments/OptiGradeTrust.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/OptiGradeTrust.py) | [Experiments/defenses.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/defenses.py)

#### Why OptiGradTrust Evolved to v4

Empirical analysis across Experiments 10–14 revealed why early trust defenses underperformed undefended FedAvg (`84.48%` in Exp 7) under stealthy 50% label-flipping (`Exp10` = `78.04%`, `Exp11` = `78.48%`, `Exp12` = `78.61%`, `Exp13` = `78.57%`):
1. **Unconditional Norm-Rank Backstop**: The old backstop trimmed the top and bottom `TRUST_TRIM_RATIO` (`30%`) of clients by norm rank *every round*—discarding 6 out of 10 updates per round regardless of whether an attacker was active, starving non-IID training.
2. **Cross-Client-Only Norm Penalty**: Under Dirichlet non-IID splits, honest clients naturally have different gradient norms from the cohort median and were falsely penalized.
3. **Compressed Raw Trust Band**: Raw scores under subtle label-flipping clustered tightly in `[0.86, 0.996]`, so linear normalization barely down-weighted malicious clients.

**OptiGradTrust v4** (`Exp14`) solves all three issues and recovers test accuracy to **`84.68%`** (`84.78%` peak), outperforming Krum (`79.62%`), Manhattan (`84.00%`), prior Trust v1–v3 (`78.04%–78.61%`), and undefended FedAvg (`84.48%`).

#### OptiGradTrust v4 End-to-End Defense Pipeline

```mermaid
flowchart TD
    IN["Decrypted Client Updates {u_i} & IDs\n(Round r)"] --> WU{"Warm-Up Guard\nr < 5?"}

    WU -- "Yes (r < 5)" --> WU_ACT["Uniform weights 1/n\ntrim_ids = empty set\nPlain FedAvg aggregation"]
    WU -- "No (r >= 5)" --> PRE["Pre-Aggregation Step"]

    subgraph PRE_BOX["1. Pre-Aggregation Weighting & Trust-Gated Trimming"]
        PRE --> W_GET["trust_mgr.get_weights(client_ids, r)\nNormalize current EMA scores S_i"]
        PRE --> T_GET["trust_mgr.get_trim_ids(client_ids, r)\nCheck z = (mean - S_i)/std > 1.25\nAND gap = (mean - S_i) > 0.05\n(Cap <= 40% of cohort)"]
        W_GET & T_GET --> FILTER["Exclude trim_ids (if any)\nRe-normalize kept trust weights"]
    end

    FILTER --> AGG["2. Weighted Aggregation (defenses.py)\nFedAvg: sum(w_i * u_i) -> u_agg\n(Also supports Krum modifiers / Manhattan weights)"]

    WU_ACT --> AGG
    AGG --> POST

    subgraph POST["3. Post-Aggregation Multi-Signal Scoring (update_scores)"]
        direction TB
        S1["Signal A: Direction & Self-Referential Norm\n- cos_score = (cos(u_i, u_agg) + 1) / 2\n- ratio = 0.5 * (||u_i|| / self_med) + 0.5 * (||u_i|| / cohort_med)\n- norm_score = exp(-((ratio - 1)^2) / 0.5)\n- cosine_raw = 0.5 * cos_score + 0.5 * norm_score"]
        S2["Signal B: Rotating Loss & Class-Spike Check\n- Sample k=5 stratified batches (seed=r)\n- relative_delta = (loss_i - base_loss) / base_loss\n- If delta <= 0: min(1.0, S_i * 1.05); else exp(-10 * delta)\n- Concentrated spike (0 < spiked_classes/present <= 0.25, >0.3): x 0.5"]
        S3["Fusion: Geometric Mean ('combined')\nraw = sqrt(cosine_raw * loss_raw)"]
        S4["Universal Sign Consistency Gate (Feature 2)\n- ref = element-wise median(updates)\n- sign_score = frac(sign(u_i) == sign(ref)) on |ref| > 1e-9\n- raw = raw * (0.5 + 0.5 * sign_score)"]
        S5["Monotonic Score Sharpening (v4)\nraw = raw ^ 2.5\n(Widens honest vs suspicious separation)"]
        S6["Variance-Aware Adaptive EMA (Feature 5)\n- drop = mean(hist_i) - raw\n- thresh = max(0.25, 2.0 * std(hist_i))\n- alpha = 0.60 if drop > thresh else 0.20\n- S_i <- clamp((1-alpha)*S_i + alpha*raw, 0.1, 1.0)"]

        S1 & S2 --> S3 --> S4 --> S5 --> S6
    end

    POST --> NEXT["Updated Scores & Norm Histories Ready for Round r+1"]
```

#### Mathematical & Algorithmic Details of Each OptiGradTrust v4 Layer

1. **Pre-Aggregation: Trust Weighting & Trust-Gated Statistical Trimming**
   - **`get_weights(client_ids, round_num)`**: During warm-up (`round_num < 5`), returns `[1/n, ..., 1/n]`. Afterward, normalizes current scores $S_i \in [0.1, 1.0]$ into aggregation weights $w_i = S_i / \sum_j S_j$.
   - **`get_trim_ids(client_ids, round_num)`**: Replaces the destructive unconditional norm-rank trimmer. A client $i$ is excluded from aggregation **only** when all conditions hold:
     - Not in warm-up (`round_num >= 5`) and cohort size $\ge 4$ with non-zero variance ($\sigma_S \ge 10^{-6}$).
     - Relative z-score outlier: $z_i = \frac{\mu_S - S_i}{\sigma_S} > 1.25$ (`TRUST_TRIM_Z_THRESHOLD`).
     - Absolute score gap: $\mu_S - S_i > 0.05$ (`TRUST_TRIM_MIN_GAP`).
     - Total trimmed clients capped at $\lfloor 0.4 \cdot n \rfloor$ (`TRUST_TRIM_MAX_FRACTION`), keeping the lowest-scoring suspects. When scores are homogeneous (no confident suspect), **zero** clients are trimmed.

2. **Signal A — Cosine Alignment + Self-Referential Norm Baseline**
   - Measures directional alignment against the round's aggregate:
     $$\text{cos\_score}_i = \frac{\cos(u_i, u_{\text{agg}}) + 1}{2} \in [0, 1]$$
   - Computes both cross-client norm ratio ($r_{\text{cross}} = \|u_i\|_2 / \text{median}_j(\|u_j\|_2)$) and each client's personal historical norm ratio ($r_{\text{self}} = \|u_i\|_2 / \text{median}(\text{norm\_history}_i)$ once $\ge 3$ rounds are recorded), blended via `SELF_NORM_BLEND = 0.5`:
     $$r_i = 0.5\, r_{\text{self}} + 0.5\, r_{\text{cross}}, \qquad \text{norm\_score}_i = \exp\!\left(-\frac{(r_i - 1)^2}{0.5}\right)$$
   - Blended via `TRUST_NORM_PENALTY = 0.5`: $\text{cosine\_raw}_i = 0.5\,\text{cos\_score}_i + 0.5\,\text{norm\_score}_i$.

3. **Signal B — Rotating Stratified Validation & Concentrated Class-Loss Spike Detection**
   - On first use, `build_validation_pool()` indexes test batches per class (`batches_per_class=3`). Each round, `sample_validation_batches(pool, round_num, k=5)` deterministically rotates the evaluation batches by `round_num` so attackers cannot overfit to a static probe set.
   - Evaluates scalar loss change $\delta_i = (\mathcal{L}(w + u_i) - \mathcal{L}(w)) / \max(\mathcal{L}(w), 10^{-8})$:
     - If $\delta_i \le 0$: $\text{loss\_raw}_i = \min(1.0, S_i \cdot 1.05)$ (gentle trust recovery).
     - If $\delta_i > 0$: $\text{loss\_raw}_i = \exp(-10 \cdot \delta_i)$.
   - **Per-Class Spike Fingerprint (`_is_concentrated_spike`)**: Computes per-class cross-entropy losses. If the fraction of classes spiking by $> 0.3$ lies in $(0, 0.25]$ (concentrated damage on 1–2 classes, typical of targeted label flipping rather than uniform non-IID shift), `loss_raw` is halved ($\times 0.5$).

4. **Geometric Mean Fusion (`'combined'`)**
   - $\text{raw}_i = \sqrt{\text{cosine\_raw}_i \cdot \text{loss\_raw}_i}$, forcing an adversary to bypass both gradient geometry and validation loss simultaneously.

5. **Universal Sign Consistency Gate (Feature 2)**
   - Builds a coordinate-wise median reference $u_{\text{ref}} = \text{median}_j(u_j)$ across clients (when $n \ge 2$). Over all active coordinates ($|u_{\text{ref}}| > 10^{-9}$), computes the fraction of matching signs:
     $$\text{sign\_score}_i = \frac{1}{|M|} \sum_{d \in M} \mathbb{I}[\text{sign}(u_{i,d}) = \text{sign}(u_{\text{ref}, d})] \in [0, 1]$$
   - Applies a mode-agnostic multiplicative gate: $\text{gate}_i = 0.5 + 0.5 \cdot \text{sign\_score}_i \in [0.5, 1.0]$.

6. **Monotonic Score Sharpening (v4)**
   - Applies $\text{raw}_i \leftarrow \text{raw}_i^{2.5}$ (`TRUST_SHARPEN_EXPONENT = 2.5`). Because $x^{2.5}$ is strictly monotonic on $[0, 1]$, client rankings stay identical while honest scores ($\approx 0.99 \to 0.975$) separate cleanly from mildly degraded suspicious scores ($0.85 \to 0.666$, $0.50 \to 0.177$).

7. **Variance-Aware Adaptive EMA (Feature 5, Non-IID Safe)**
   - `_adaptive_alpha` computes each client's personal score mean $\mu_{i,\text{hist}}$ and standard deviation $\sigma_{i,\text{hist}}$ over the sliding window (`TRUST_WINDOW = 5`, when $\ge 3$ entries exist).
   - Sudden drop check:
     $$\mu_{i,\text{hist}} - \text{raw}_i > \max(0.25,\; 2.0 \cdot \sigma_{i,\text{hist}})$$
   - If triggered (e.g., a sleeper attacker turning malicious), EMA speed jumps from `0.20` to `0.60` (`TRUST_TEMPORAL_BOOST_ALPHA`) to penalize rapidly; volatile honest non-IID clients with naturally higher $\sigma_{i,\text{hist}}$ are shielded by the $2\sigma$ personalized bound.
   - Final trust score is clamped to $[0.1, 1.0]$. Absent clients gently decay toward `TRUST_MIN = 0.1`.

#### Baseline & Companion Defenses (`Experiments/defenses.py`)

`FLServer` delegates vector aggregation to `create_defense(defense_name, trust_manager)`:
- **`FedAvgDefense`**: Weighted average; blends base weights and `trust_weights` element-wise before normalization. Primary aggregator paired with OptiGradTrust v4.
- **`KrumDefense` (Multi-Krum)**: Computes pairwise squared L2 distances, sums each client's $(n - f - 2)$ nearest-neighbor distances ($f=1$), multiplies by `get_krum_modifiers` ($2 - S_i$) if trust is active, and averages the lowest $m=5$ updates.
- **`ManhattanDistanceDefense`**: Computes coordinate-wise median, measures L1 distances, halves weights of outliers exceeding $\mu_d + 2.0\sigma_d$, and optionally multiplies by `get_manhattan_weights`.

---

### Layer 7: FL Orchestration Layer (`federated_learning.py`)

📍 [federated_learning.py](file:///c:/Users/chanikya/Desktop/btp/federated_learning.py)

Coordinates `FLClient`, `FLServer`, and `FederatedLearner.perform_round()`:

1. **Broadcast**: Server switches global model to `eval()` and deep-copies `state_dict()` to all 10 clients; updates `client.round_num` for cosine LR scheduling.
2. **Local Training (`FLClient.local_train`)**: Clones model, computes cosine-annealed SGD LR ($\eta_r = \eta_0 \cdot 0.5(1 + \cos(\pi r / R))$, floored at $0.01\eta_0$, momentum `0.9`, `nesterov=True`, `weight_decay=1e-4`), trains 3 local epochs (with optional `apply_data_poisoning`), and clips gradients (`max_norm=5.0`).
3. **Update Delta & Optional Byzantine Attack**: `compute_update()` computes `local.get_state_dict_flat() - global.get_state_dict_flat()`; if `apply_model_poisoning`, Byzantine clients scale by `-10.0`.
4. **Encrypt & Sign (`FLClient.encrypt_and_sign_update`)**: Runs ML-KEM-768 $\to$ HKDF-SHA256 $\to$ AES-256-GCM $\to$ ML-DSA-65.
5. **Verify & Decrypt (`FLServer.verify_and_decrypt_updates`)**: Fail-fast ML-DSA verification $\to$ ML-KEM decapsulation $\to$ AES-GCM decryption $\to$ deserialization.
6. **Loss-Impact Probing (Step 4.5)**: When `TRUST_SCORING_METHOD in ('loss', 'combined')`, temporarily applies each client's update to measure scalar and per-class loss changes on the round's rotating stratified validation batches, then restores the server model.
7. **Aggregate & Update Global Model**: Runs `FLServer.aggregate_updates()`, updates `self.model` via `current_flat + 1.0 * aggregated_update`, and evaluates on the full 10,000-image test set.

---

### Layer 8: Infrastructure, Checkpointing & Multi-Seed Evaluation

- **Crash Recovery (`checkpoints/checkpoint.py`)**: `CheckpointManager` saves `model_round_XXXX.pt` + atomic `progress.json` (`.tmp` $\to$ `replace()`) every 5 rounds and on the final round, retaining the last 3 checkpoints and writing a `DONE` marker on completion.
- **Metrics & Visualization (`Experiments/metrics.py`)**: `MetricsTracker` flushes `*_metrics_live.json` and `*_summary_live.json` after every round, then exports final JSON/Pickle summaries, accuracy/loss/timing plots, and per-client trust evolution charts (`*_trust_scores.png`).
- **Single-Run Suite (`Experiments/experiments.py`)**: `ExperimentRunner` executes Experiments 1–14 (`run_all_experiments()` compares all runs via `ComparisonAnalyzer`).
- **Multi-Seed Statistical Evaluation (`Experiments/experiments_multiseed.py`)**: `MultiSeedRunner` executes **Experiment 15** across 3 scenarios (`clean`, `byzantine`, `labelflip`) $\times$ 2 defenses (`fedavg` vs `optigradtrust_v4`) $\times$ $N$ seeds (default `42..46`) under identical initializations and deterministic `SeededAttackManager` targets. `analyze_experiment_15()` outputs:
  - `summary_table.csv` / `.md`: Mean $\pm$ std (ddof=1), last-5 mean, min/max.
  - `paired_comparison.csv` / `.md`: Paired differences (`v4 - FedAvg`), 95% Student-$t$ CIs, paired $t$-test & Wilcoxon signed-rank $p$-values, Cohen's $d_z$, and win counts.
  - Visualizations: `bar_chart.png`, `accuracy_curves.png`, and `paired_diff.png` under `results/exp15_multiseed/`.

---

## Complete Experiments Summary (Exp 1 – Exp 15)

Observed results below are from the 50-round CIFAR-10 (`DIRICHLET_ALPHA = 1.0`, 10 clients, 3 attackers) summaries in `results/*_summary.json`:

| Exp | Name | Attack | PQC | Defense / Trust Method | Final Acc | Max Acc | Key Finding |
|---|---|---|---|---|---|---|---|
| **1** | Clean FL + FedAvg | None | ❌ | FedAvg | **86.50%** | 86.61% | Clean upper-bound baseline |
| **2** | Byzantine + PQC + FedAvg | Model Poison (`-10x`) | ✅ | FedAvg | **10.00%** | 10.00% | PQC secures transit only; model collapses |
| **3** | Byzantine + PQC + Krum | Model Poison (`-10x`) | ✅ | Multi-Krum (`m=5, f=1`) | **82.74%** | 82.78% | Geometry rejects inverted gradients |
| **4** | Byzantine + PQC + Manhattan | Model Poison (`-10x`) | ✅ | Manhattan L1 | **10.00%** | 10.00% | Fails when 30% scaled outliers distort mean/std threshold |
| **5** | Byzantine + PQC + Cosine Trust | Model Poison (`-10x`) | ✅ | FedAvg + Cosine Trust | **84.13%** | 84.23% | Cosine + norm penalty neutralizes sign flips |
| **6** | Byzantine + PQC + Loss Trust | Model Poison (`-10x`) | ✅ | FedAvg + Loss Trust | **83.93%** | 84.05% | Validation loss detects destructive updates |
| **7** | Data Poisoning + PQC + FedAvg | Label Flip (`50%`) | ✅ | FedAvg | **84.48%** | 84.72% | Subtle stealthy attack baseline |
| **8** | Data Poisoning + PQC + Krum | Label Flip (`50%`) | ✅ | Multi-Krum (`m=5, f=1`) | **79.62%** | 80.11% | Discards honest non-IID diversity |
| **9** | Data Poisoning + PQC + Manhattan | Label Flip (`50%`) | ✅ | Manhattan L1 | **84.00%** | 84.01% | Slightly trails FedAvg under non-IID skew |
| **10** | Data Poisoning + PQC + Cosine Trust | Label Flip (`50%`) | ✅ | FedAvg + Cosine (old trim) | **78.04%** | 78.53% | Hurt by unconditional 30% norm-rank trimming |
| **11** | Data Poisoning + PQC + Loss Trust | Label Flip (`50%`) | ✅ | FedAvg + Loss (old trim) | **78.48%** | 78.76% | Hurt by unconditional 30% norm-rank trimming |
| **12** | Data Poisoning + PQC + Combined Trust | Label Flip (`50%`) | ✅ | FedAvg + Combined (old trim) | **78.61%** | 78.67% | Hurt by unconditional 30% norm-rank trimming |
| **13** | Data Poisoning + PQC + OptiGradTrust | Label Flip (`50%`) | ✅ | Sign Gate + Adaptive Alpha | **78.57%** | 78.71% | Still capped by unconditional norm-rank trim & flat scores |
| **14** | **Data Poisoning + PQC + OptiGradTrust v4** | Label Flip (`50%`) | ✅ | **Sharpening + Self-Norm + Trust-Gated Trim** | **84.68%** | **84.78%** | **Best defense under data poisoning; outperforms all baselines** |
| **15** | **Multi-Seed Statistical Evaluation** | Clean / Byzantine / LabelFlip | ✅ | FedAvg vs OptiGradTrust v4 | *(N-seed sweep)* | *(N-seed sweep)* | Paired $t$-test, Wilcoxon, 95% CI, Cohen's $d_z$ (`results/exp15_multiseed/`) |
