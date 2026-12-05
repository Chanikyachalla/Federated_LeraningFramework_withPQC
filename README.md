# Post-Quantum Secure Federated Learning with OptiGradTrust v4

A Byzantine- and data-poisoning-resilient Federated Learning (FL) framework on non-IID CIFAR-10, secured end-to-end with **NIST-standardized Post-Quantum Cryptography (ML-KEM-768 + ML-DSA-65)** and defended by **OptiGradTrust v4**.

---

## Proposed Architecture

```mermaid
flowchart TB
    subgraph CLIENTS["1. Clients (10 Non-IID CIFAR-10 Nodes)"]
        C_TR["Local Training\nResNet-style CIFAR10CNN\n(3 epochs, Cosine LR, BN sync)"]
        C_AT["Optional Threat Simulation\nByzantine (-10x delta) /\nLabel Flip (50%)"]
        C_TR --> C_AT
    end

    subgraph PQC_TX["2. Client-Side Post-Quantum Security"]
        KEM_E["ML-KEM-768 Encapsulate\nFresh 32B secret per update"]
        KDF_E["HKDF-SHA256 + AES-256-GCM\nAAD = client_id || round_num"]
        DSA_S["ML-DSA-65 Sign\nBound payload (ID, round, KEM CT, nonce, CT)"]
        KEM_E --> KDF_E --> DSA_S
    end

    subgraph PQC_RX["3. Server-Side Fail-Fast Verification & Decryption"]
        DSA_V["Verify ML-DSA-65 Signature First\n(Drop forged/replayed packets)"]
        KEM_D["ML-KEM-768 Decapsulate ->\nHKDF-SHA256 -> AES-256-GCM Decrypt"]
        DSA_V --> KEM_D
    end

    subgraph OPTIGRAD["4. OptiGradTrust v4 Defense Layer"]
        PRE["Pre-Aggregation (r >= 5)\nNormalize Trust Weights &\nTrust-Gated Trim (z > 1.25 & gap > 0.05, <=40%)"]
        AGG["Trust-Weighted FedAvg\n(Baselines: Multi-Krum, Manhattan L1)"]
        SIG["Post-Agg Multi-Signal Scoring\nCosine + Self-Norm Baseline +\nRotating Class-Wise Loss"]
        GATE["Universal Sign Consistency Gate\n(vs. coordinate-wise median)"]
        SHARP["Score Sharpening (x^2.5) &\nVariance-Aware Adaptive EMA"]
        PRE --> AGG --> SIG --> GATE --> SHARP
    end

    GLOBAL["5. Global Model Update & Evaluation\nglobal += aggregated_update (incl. BN buffers)\nTest Accuracy + Atomic Checkpoints"]

    CLIENTS --> PQC_TX --> PQC_RX --> OPTIGRAD --> GLOBAL
    GLOBAL -. "Next Round Broadcast" .-> CLIENTS
    SHARP -. "Updated Trust & Norm History" .-> PRE
```

For a full layer-by-layer walkthrough of every module, formula, and PQC primitive, see [Architecture.md](file:///c:/Users/chanikya/Desktop/btp/Architecture.md) and [pqc_architecture.md](file:///c:/Users/chanikya/Desktop/btp/pqc_architecture.md).

---

## Key Features

- **Federated Learning Core**: ResNet-style 4-block `CIFAR10CNN` ([model.py](file:///c:/Users/chanikya/Desktop/btp/model.py)) with full `state_dict` synchronization (parameters + BatchNorm buffers) across 10 clients partitioned via Dirichlet non-IID ($\alpha = 1.0$).
- **4-Layer Post-Quantum Security** ([Experiments/pqc.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/pqc.py)):
  - **ML-KEM-768 (FIPS 203)** for per-update forward-secret key exchange
  - **HKDF-SHA256** domain-separated key derivation
  - **AES-256-GCM** authenticated encryption with `AAD = client_id || round_num`
  - **ML-DSA-65 (FIPS 204)** fail-fast signature verification over the bound payload
- **OptiGradTrust v4 Defense** ([Experiments/OptiGradeTrust.py](file:///c:/Users/chanikya/Desktop/btp/Experiments/OptiGradeTrust.py)):
  - Combines cosine alignment, **self-referential norm baselines**, rotating stratified **per-class loss spike detection**, a **universal sign consistency gate**, **monotonic score sharpening ($x^{2.5}$)**, **variance-aware adaptive EMA**, and **trust-gated statistical outlier trimming**.
- **Evaluation & Crash Recovery**: Per-round live JSON metrics, automated PNG plots, atomic checkpoints every 5 rounds, and paired multi-seed statistical testing (`Exp 15`).

---

## Project Structure

```
btp/
├── basecode.py                        # CLI entry point (Experiments 1-15)
├── config.py                          # Hyperparameters & experiment definitions
├── dataset.py                         # CIFAR-10 loader & Dirichlet non-IID split
├── model.py                           # 4-block ResNet-style CIFAR10CNN
├── federated_learning.py              # FLClient, FLServer, FederatedLearner
├── requirements.txt                   # Python dependencies
├── Architecture.md                    # Layer-by-layer architecture & OptiGradTrust v4 guide
├── pqc_architecture.md                # Deep-dive on the PQC pipeline
├── Experiments/
│   ├── OptiGradeTrust.py              # OptiGradTrust v4 trust scoring & trimming
│   ├── pqc.py                         # ML-KEM-768, HKDF, AES-256-GCM, ML-DSA-65
│   ├── pqc_simulation.py              # Standalone 7-attack PQC verification script
│   ├── defenses.py                    # FedAvg, Multi-Krum, Manhattan Distance
│   ├── attacks.py                     # Byzantine (-10x) & Label-Flip (50%) attacks
│   ├── metrics.py                     # Metrics tracking & plotting
│   ├── experiments.py                 # Single-run suite (Exp 1-14)
│   └── experiments_multiseed.py       # Paired multi-seed evaluation (Exp 15)
└── checkpoints/
    ├── checkpoint.py                  # Atomic crash-recovery CheckpointManager
    └── check_system.py                # Environment & dependency validator
```

---

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
> **Note**: `liboqs-python` enables real NIST ML-KEM-768 / ML-DSA-65 operations. If unavailable, `pqc.py` falls back to mock PQC mode for simulation/testing.

### 2. Prepare CIFAR-10 Dataset
Place the CIFAR-10 files under `data/` (`data/cifar-10-batches-py/`) or download from the [shared Google Drive](https://drive.google.com/drive/folders/1064Nd8Zphyu7dZmtOT8sntz7HV4I_ja8?usp=sharing) (otherwise `torchvision` downloads automatically on first run).

### 3. Validate Environment (Optional)
```bash
python -m checkpoints.check_system
python -m Experiments.pqc_simulation
```

---

## Usage

```bash
# Run a specific experiment (1 to 15)
python basecode.py --experiment 14

# Run all 14 single-run experiments
python basecode.py --all

# Experiment 15: Multi-seed paired statistical evaluation (FedAvg vs OptiGradTrust v4)
python basecode.py --experiment 15 --quick                     # Smoke test (2 seeds, 2 rounds)
python basecode.py --experiment 15                             # Full sweep (5 seeds, 50 rounds)
python basecode.py --experiment 15 --seeds 42 43 44 --rounds 50 --fresh
python -m Experiments.experiments_multiseed --analyze          # Re-generate tables & plots
```

---

## Experiments Overview (50 Rounds, CIFAR-10 Non-IID $\alpha = 1.0$)

| Exp | Scenario | Attack | PQC | Defense / Trust | Final Acc |
|---|---|---|---|---|---|
| **1** | Clean Baseline | None | ❌ | FedAvg | **86.50%** |
| **2** | Byzantine + PQC | Model Poison (`-10x`) | ✅ | FedAvg | **10.00%** |
| **3** | Byzantine + Krum | Model Poison (`-10x`) | ✅ | Multi-Krum (`m=5`) | **82.74%** |
| **4** | Byzantine + Manhattan | Model Poison (`-10x`) | ✅ | Manhattan L1 | **10.00%** |
| **5** | Byzantine + Cosine Trust | Model Poison (`-10x`) | ✅ | FedAvg + Cosine Trust | **84.13%** |
| **6** | Byzantine + Loss Trust | Model Poison (`-10x`) | ✅ | FedAvg + Loss Trust | **83.93%** |
| **7** | Data Poison + FedAvg | Label Flip (`50%`) | ✅ | FedAvg | **84.48%** |
| **8** | Data Poison + Krum | Label Flip (`50%`) | ✅ | Multi-Krum (`m=5`) | **79.62%** |
| **9** | Data Poison + Manhattan | Label Flip (`50%`) | ✅ | Manhattan L1 | **84.00%** |
| **10** | Data Poison + Cosine Trust | Label Flip (`50%`) | ✅ | FedAvg + Cosine Trust | **78.04%** |
| **11** | Data Poison + Loss Trust | Label Flip (`50%`) | ✅ | FedAvg + Loss Trust | **78.48%** |
| **12** | Data Poison + Combined Trust | Label Flip (`50%`) | ✅ | FedAvg + Combined Trust | **78.61%** |
| **13** | Data Poison + OptiGradTrust | Label Flip (`50%`) | ✅ | Sign Gate + Adaptive Alpha | **78.57%** |
| **14** | **Data Poison + OptiGradTrust v4** | Label Flip (`50%`) | ✅ | **Sharpening + Self-Norm + Trust-Gated Trim** | **84.68%** |
| **15** | **Multi-Seed Evaluation** | Clean / Byzantine / LabelFlip | ✅ | FedAvg vs OptiGradTrust v4 | `results/exp15_multiseed/` |
