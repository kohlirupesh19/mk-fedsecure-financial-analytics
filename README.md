# MK-FedSecure: Multi-Key Homomorphic Encryption-Enabled Adaptive Federated Intelligence

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![OpenFHE](https://img.shields.io/badge/Crypto-OpenFHE%20Threshold%20CKKS-teal.svg)](https://github.com/openfheorg/openfhe-development)

Official implementation, reproducible experimental suite, cryptographic benchmarks, figures, and conference manuscript for:

> **Computational Intelligence-Based Privacy-Preserving Federated Learning for Secure Financial Analytics Using Deep Learning and Multi-Key Homomorphic Encryption**

---

## Key Contributions

1. **AR-FIN (Adaptive Residual Financial Intelligence Network)**: A compact 25,731-parameter deep neural architecture combining feature embedding, pre-norm residual blocks, Squeeze-and-Excitation behaviour attention, and an auxiliary reconstruction anomaly branch. Its parameter footprint packs cleanly into **4 CKKS ciphertexts** (8,192 slots each at `ringDim = 16,384`).
2. **Genuine OpenFHE Threshold Multiparty CKKS (`src/cpp/mkhe_ckks_engine.cpp`)**: Interactive distributed key generation (`MultipartyKeyGen`) across independent institutional secret key shares $sk_1, \dots, sk_N$ (no trusted dealer), ciphertext-only weighted aggregation at the honest-but-curious coordinator (`EvalMult` + `EvalAdd`), and threshold partial decryption (`MultipartyDecryptLead` + `MultipartyDecryptMain` + `MultipartyDecryptFusion`) at **`HEStd_128_classic`** (128-bit classical lattice security).
   - **Cryptographic precision & honesty note**: This implementation uses *Threshold Multiparty CKKS* (Asharov et al., 2012; Mouchet et al., 2021) under an interactively derived joint public key — **not** arbitrary dynamic-key CDKS multi-key ciphertext evaluation. Training occurs in plaintext locally at each institution; only model update aggregation is executed homomorphically.
3. **Adaptive Block-Scheduled Encrypted Aggregation**: Data-independent round-robin active-block scheduling with residual error feedback reduces ciphertext upload volume and homomorphic encryption overhead by ~40–50% after warmup without leaking gradient locations.
4. **Authentic 180,000-Transaction Benchmark**: Deduplicated stratified temporal subset of the ULB European Credit Card Fraud Detection dataset (OpenML ID 1597), strictly split into future validation and test windows with zero synthetic rows.

---

## Repository Structure

```
mk-fedsecure-financial-analytics/
├── configs/                # YAML configs (model, encryption, federated, experiments)
├── data/
│   ├── DATA_DICTIONARY.md  # Full schema, cleaning, and partitioning documentation
│   └── dataset_summary.json
├── src/
│   ├── cpp/                # Native OpenFHE Threshold Multiparty CKKS C++ engine
│   ├── cryptography/       # Python bridge + SecAgg pairwise masking baseline
│   ├── data/               # Dataset preparation & Dirichlet non-IID partitioning
│   ├── models/             # AR-FIN, SimpleMLP, FT-Transformer, FraudAutoencoder
│   ├── federated/          # Federated training engine & adaptive aggregation
│   └── evaluation/         # Metrics, bootstrap CIs, and 18-figure plotting suite
├── experiments/
│   └── run_all.py          # Complete reproducible multi-seed experimental suite
├── results/
│   ├── metrics/            # Raw JSON experimental logs & test predictions
│   ├── tables/             # Summary CSV tables
│   ├── figures/            # 18 publication-grade figures (PDF + 300 DPI PNG)
│   └── statistical_tests/  # Paired bootstrap CIs, Wilcoxon, Friedman tests
├── models/
│   └── model_card.md       # Intended use, limits, and ethical considerations
├── paper/
│   ├── manuscript.tex      # Complete conference manuscript (LaTeX)
│   ├── manuscript.pdf      # Compiled conference-ready PDF
│   └── references.bib      # Verified BibTeX citations with DOIs
└── tests/
    ├── test_crypto.py      # OpenFHE encryption, decryption & wrong-key tests
    └── test_data.py        # Temporal leakage & partition integrity tests
```

---

## Threat Model & Cryptographic Assumptions

- **Coordinator**: Honest-but-curious. Holds **no** secret key share and observes only CKKS ciphertexts during aggregation.
- **Participating Institutions**: Semi-honest. Retain raw transaction records and private secret key share $sk_i$ locally. Single unauthorized key share fails decryption (`wrong_key_max_err > 1e30`).
- **Residual Risks**: Homomorphic encryption protects in-transit and coordinator-observed model updates; it does not prevent poisoning from malicious updates, compromised endpoints, or membership inference on the decrypted global model without additional differential privacy or Byzantine-robust aggregation.

---

## Reproducibility

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build the native OpenFHE C++ engine (requires OpenFHE + CMake)
cd src/cpp && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4
cp mkhe_ckks_engine .. && cd ../../..

# 3. Download & prepare 180,000-row ULB Credit Card dataset
python3 src/data/prepare_dataset.py

# 4. Run unit tests (crypto correctness, wrong-key failure, leakage checks)
python3 -m pytest tests/ -v

# 5. Execute all 12 experiments (3 seeds each)
PYTHONPATH=. KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python3 experiments/run_all.py

# 6. Generate all 18 figures (PDF + PNG)
PYTHONPATH=. python3 src/evaluation/generate_figures.py
```

---

## Security Notice

This repository contains **no** confidential banking records, **no** credentials, and **no** secret cryptographic keys. Raw datasets (`*.arff`, `*.csv`), compiled binaries, and key material (`*.sk`, `*.key`, `*.pem`) are excluded via `.gitignore`.
