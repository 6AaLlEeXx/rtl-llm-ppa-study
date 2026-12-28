# ppa_kernel/regression/ — from kernels to predictions and scores

| file | contents |
|---|---|
| `krr.py` | `KRR`: λ = `lambda_rel` · ‖K_train‖_op (power iteration); `exact` (Cholesky, float64), `nystrom` (m landmark columns), `cg` (Jacobi-preconditioned); an all-zero kernel predicts 0; `fit_features` for K = ΦΦᵀ |
| `metrics.py` | PCC, Spearman, R², MAE, MAPE; `METRICS` is the column order of the result files |

Both are plain numpy and know nothing about the pipeline.
