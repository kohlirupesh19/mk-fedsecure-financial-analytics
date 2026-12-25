# Model Card — AR-FIN (Adaptive Residual Financial Intelligence Network)

## Model Overview
- **Architecture**: Feature Embedding → 2 Pre-Norm Residual Blocks → Squeeze-and-Excitation Financial Behaviour Attention → Auxiliary Reconstruction Anomaly Branch → Classification Head.
- **Input dimension**: 33 standardized financial transaction features.
- **Trainable parameters**: 25,731 (packs into 4 CKKS ciphertexts at `ringDim = 16384`, 8,192 slots each).
- **Training objective**: Class-weighted binary focal loss ($\gamma=2.0$) + auxiliary reconstruction MSE loss ($\lambda_{\text{anom}}=0.1$) + FedProx/MK-FedSecure proximal term ($\mu=0.01$).

## Intended Use
- Research benchmark for privacy-preserving cross-institution financial fraud detection under Threshold Multiparty CKKS encrypted aggregation.
- Not approved as a standalone production payment-blocking decision system without bank-specific validation, drift monitoring, and human-in-the-loop compliance review.

## Limitations & Ethical Considerations
- Evaluated on anonymized PCA-transformed European card transactions (`V1`–`V28`) from 2013; modern fraud vectors and real-time merchant graphs differ.
- Threshold calibration is performed on a held-out temporal validation split to balance false positives and missed fraud.
- Encryption protects in-transit and coordinator-observed model updates; it does not eliminate poisoning or inference risk from the released global model.
