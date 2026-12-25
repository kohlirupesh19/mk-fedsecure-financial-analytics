# Data Dictionary — MK-FedSecure Financial Analytics Dataset

## Source & Licensing
- **Dataset**: ULB European Credit Card Fraud Detection Dataset (Dal Pozzolo et al., 2015/2018)
- **Repository**: OpenML Dataset ID `1597` (`creditcard`)
- **Direct URL**: https://www.openml.org/data/v1/download/1673544/creditcard.arff
- **License**: Public (OpenML Public / ODbL)
- **Original Dimensions**: 284,807 transactions × 31 columns (492 frauds, 0.1727%)

## Cleaning & Sampling Pipeline (`src/data/prepare_dataset.py`)
1. **Missing values**: 0 missing values in raw source.
2. **Deduplication**: 1,081 exact duplicate rows removed → 283,726 unique records (473 unique frauds, 0.1667%).
3. **Stratified Subset Selection**: Deterministic stratified sampling (`seed=42`) yielding **180,000 unique authentic transactions** (300 frauds, 0.1667%). No synthetic transactions are added.
4. **Temporal Split (70% / 15% / 15%)**:
   - **Train**: 125,999 rows (223 frauds, 0.1770%) — earliest 70% of timeline
   - **Validation**: 27,000 rows (36 frauds, 0.1333%) — middle 15% of timeline
   - **Test**: 27,001 rows (41 frauds, 0.1518%) — latest 15% of timeline (strictly unseen future)
5. **Standardization**: `StandardScaler` fit strictly on the training split and applied to validation and test splits.

## Feature Schema (33 input features + 1 binary target)

| Feature | Type | Description |
|---|---|---|
| `Time` | float | Seconds elapsed between transaction and first recorded transaction |
| `V1`–`V28` | float | Anonymized PCA-transformed transaction features provided by ULB |
| `Amount` | float | Transaction monetary amount (EUR) |
| `log_Amount` | float | Engineered: `log1p(max(Amount, 0))` (stateless) |
| `hour_sin` | float | Engineered: `sin(2π · (Time mod 86400) / 86400)` |
| `hour_cos` | float | Engineered: `cos(2π · (Time mod 86400) / 86400)` |
| `Class` | int (0/1) | Target label: `0` = legitimate, `1` = fraudulent |

## Federated Partitioning
- **IID (`iid_n8.npz`)**: Stratified uniform random split across $N=8$ institutions.
- **Non-IID (`non_iid_a05_n8.npz`)**: Dirichlet label/volume skew ($\alpha=0.5$) combined with covariate sorting on `log_Amount` and `V1` across $N=8$ institutions.
- **Severe Non-IID (`non_iid_a02_n8.npz`)**: Dirichlet ($\alpha=0.2$) across $N=8$ institutions.
- **Scalability (`non_iid_a05_n{4,6,8,10,12}.npz`)**: Dirichlet ($\alpha=0.5$) partitions for client-count scaling experiments.
