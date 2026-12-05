# KL Compression Noise Covariance Interface and `smooth_split` Migration Guide

Date: 2026-12-05

## 1. Background and Root Cause

Previously, KL (Karhunen-Loève) compression in downstream projects passed the full sub-box noise sample array `X_noise` (e.g., all `N = 512` sub-boxes) directly into `Compressor(method='kl').fit(...)`, and then projected the same `N` sub-boxes through the fitted KL matrix `P` to estimate the compressed likelihood covariance `P @ C_hat @ P.T`.

When the raw data-vector dimension `p` is comparable to `N` (for example, joint multi-weight MCF with `p = 345, N = 512`), reusing the same unregularized sample covariance for both training and inference introduces a compounding bias:

1. Finite-sample Marčenko-Pastur dispersion systematically suppresses the smallest eigenvalues of the raw sample covariance `C_hat_N`.
2. Solving `C_signal v = lambda C_hat_N v` actively selects directions aligned with those underestimated noise eigenvalues.
3. Evaluating the compressed covariance on the exact same `N` sub-boxes produces an artificially near-identity covariance (condition number ~1) with understated variance, leading to overconfident posteriors and inflated FoM.

To resolve this cleanly without coupling `LSS_python` to any single project's sub-box grid layout or volume scaling, `LSS_python` now accepts a precomputed noise covariance matrix `cov_noise` directly in `Compressor.fit`, while the train/eval split and off-diagonal smoothing protocol (`smooth_split`) is implemented on the downstream project side.

---

## 2. Changes in `LSS_python`

Modified file: `src/LSS_python/compressor.py`

### 2.1 `Compressor.fit` / `Compressor._fit_kl`

```python
class Compressor:
    def fit(
        self,
        X_signal=None,
        *,
        n_components=None,
        pca_ratio_sum_max=None,
        X_noise=None,
        snr_variance_threshold=None,
        snr_threshold=None,
        fiducial_array=None,
        parameter_points=None,
        function_values=None,
        cov_matrix=None,
        cov_noise=None,
    )
```

New keyword-only parameter:

- `cov_noise : ndarray, shape (n_features, n_features), optional`
  Precomputed symmetric positive-definite noise covariance matrix used as the right-hand side of `scipy.linalg.eigh(cov_signal, cov_noise)`.

Validation and behavior rules:

1. **KL only**: Passing `cov_noise` when `self.method != 'kl'` raises `ValueError("cov_noise is only supported for KL compression")`.
2. **Mutual exclusivity**: Passing both `X_noise` and `cov_noise` raises `ValueError("X_noise and cov_noise are mutually exclusive")`.
3. **Default fallback**: If both `X_noise` and `cov_noise` are `None`, `cov_noise = np.eye(n_features)` is used (unchanged).
4. **Type and finiteness**: `cov_noise` is converted via `np.asarray(cov_noise, dtype=np.float64)`. Any `NaN`/`Inf` raises `ValueError("cov_noise must contain only finite values")`. Shape must equal `(n_features, n_features)`.
5. **Symmetry & positive-definiteness**: `eigh(cov_signal, cov_noise)` assumes `cov_noise` is symmetric positive definite (SPD). Callers must explicitly symmetrize (`0.5 * (C + C.T)`) and ensure positive-definiteness before calling `fit`.

### 2.2 Backward Compatibility

- Existing positional/keyword arguments, `X_noise` path, `transform()`, `save()`, `load()`, and attributes (`_projection`, `n_components`, `_kl_variance_ratios`, `_eigenvalues_all`) are preserved.
- Reminder: `snr_variance_threshold` is a **variance (power) ratio** threshold `lambda = Var(signal_mode) / Var(noise_mode) >= threshold`, not an amplitude SNR (for amplitude SNR `rho`, pass `rho ** 2`). `snr_threshold` remains a deprecated alias emitting `FutureWarning` and cannot be passed together with `snr_variance_threshold`.

---

## 3. Downstream `smooth_split` Protocol

When updating another project that calls `Compressor(method='kl')`, implement the following four-part protocol so that KL basis training and likelihood covariance estimation use strictly disjoint sub-box sets.

### 3.1 Deterministic Train / Eval Split

Split the sub-box bank into disjoint `train_indices` (1/4 of sub-boxes) and `eval_indices` (3/4 of sub-boxes):

- For a standard `512 = 8 x 8 x 8` cubic sub-box grid flattened in grid order:

```python
import numpy as np

def kl_split_indices(n_sub: int, train_stride: int = 4, fold: int = 0):
    grid_sum = (
        np.indices((8, 8, 8)).sum(axis=0).ravel() if n_sub == 512 else np.arange(n_sub)
    )
    train = grid_sum % train_stride == fold
    return np.flatnonzero(train), np.flatnonzero(~train)
```

This yields `128` spatially interleaved training sub-boxes and `384` held-out evaluation sub-boxes (for `n_sub = 512`). If a downstream project uses a different sub-box ordering or grid shape, adapt `grid_sum` accordingly so the training subset stays spatially uniform across the box.

### 3.2 Training-Side Block-Smoothed Noise Covariance (`C_train_smooth`)

Because `n_train = 128` can be smaller than `n_features` (e.g. `p = 345`), the raw 128-subbox sample covariance is rank-deficient and must be smoothed in correlation space before passing as `cov_noise`:

- Default hyperparameters: `SMOOTH_SIGMA = 4.0`, `SMOOTH_EIG_FLOOR = 1e-2`.
- Volume scaling: use the **full-bank** scaling `volume_factor / n_sub_total` (matching the target survey/box volume), with **no high-dimensional Hartlap factor** during KL training (so the eigenvalue cutoff `lambda >= snr_variance_threshold` remains at the true signal-to-noise scale).
- Block structure: `n_blocks = 1` for a single statistic (`115` bins), or `n_blocks = n_weights` for a joint multi-weight vector (`n_blocks * block_width == n_features`, `block_width >= 3`).

Reference implementation:

```python
import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter

def build_smoothed_kl_noise_cov(
    noise_train: np.ndarray,
    n_sub_total: int,
    n_blocks: int,
    volume_factor: float,
    sigma: float = 4.0,
    eig_floor: float = 1e-2,
) -> np.ndarray:
    n_train, n_features = noise_train.shape
    block_width = n_features // n_blocks
    covariance = np.cov(noise_train, rowvar=False) * (volume_factor / n_sub_total)
    std = np.sqrt(np.maximum(np.diag(covariance), 1e-30))
    scale = np.outer(std, std)
    correlation = covariance / scale

    for row in range(0, n_features, block_width):
        for col in range(0, n_features, block_width):
            block = correlation[row : row + block_width, col : col + block_width]
            diagonal = np.diag(block).copy()
            # Replace the same-mu ridge with neighbor averages before 2D smoothing
            # so the diagonal peak does not bleed into off-diagonal correlations.
            adjacent = (np.diag(block, 1) + np.diag(block, -1)) * 0.5
            neighbors = np.r_[adjacent[0], (adjacent[:-1] + adjacent[1:]) * 0.5, adjacent[-1]]
            np.fill_diagonal(block, neighbors)
            block[:] = gaussian_filter(block, sigma=sigma, mode="nearest")
            np.fill_diagonal(block, diagonal)

    correlation = 0.5 * (correlation + correlation.T)
    eigenvalues, eigenvectors = eigh(correlation)
    if eigenvalues[0] < eig_floor:
        correlation = (eigenvectors * np.maximum(eigenvalues, eig_floor)) @ eigenvectors.T
    covariance = correlation * scale
    return 0.5 * (covariance + covariance.T)
```

Then fit the compressor with `cov_noise` instead of `X_noise`:

```python
from LSS_python.compressor import Compressor

compressor = Compressor(method="kl")
compressor.fit(
    X_signal,
    cov_noise=C_train_smooth,
    snr_variance_threshold=snr_variance_threshold,
)
```

### 3.3 Persisting Split Metadata with the KL Model

Save the split metadata alongside `kl_model.pkl` (e.g., in `training.json` and `selection.json`) so every downstream consumer knows which rows are held out and can reject legacy models:

```json
{
  "kl_cov_mode": "smooth_split",
  "kl_noise_volume_factor": 1.953125,
  "n_noise_vectors_total": 512,
  "n_train_subboxes": 128,
  "n_eval_subboxes": 384,
  "train_indices": [0, 4, ...],
  "eval_indices": [1, 2, 3, ...],
  "smooth_sigma": 4.0,
  "smooth_eig_floor": 0.01,
  "n_blocks": 3
}
```

### 3.4 Inference / Likelihood Covariance Estimation on Held-Out Sub-Boxes

At inference / payload / Fisher / MCMC time:

1. Load and validate the model's `training.json` metadata (`kl_cov_mode == "smooth_split"`, matching `n_noise_vectors_total`, `smooth_sigma`, `smooth_eig_floor`, `kl_noise_volume_factor`, and deterministic `train_indices`/`eval_indices`). Fail fast if missing or stale.
2. Project all `N` raw noise vectors into the `k`-dimensional KL space: `Z_all = compressor.transform(X_noise_all)` (`shape = (N, k)`).
3. Compute the `k x k` compressed covariance using **only `Z_all[eval_indices]`** with the low-dimensional Hartlap factor `H_{k, N_eval} = (N_eval - k - 2) / (N_eval - 1)`:

```python
from LSS_python.cov import get_cov_matrix
from scipy.linalg import cholesky

assert len(eval_indices) > k + 2
cov_kl = np.asarray(
    get_cov_matrix(
        Z_all[eval_indices],
        cov_type="normal",
        use_Hartlab=True,
        volume_factor=volume_factor / n_sub_total,
    )
).reshape(k, k)
cholesky(cov_kl)  # verify SPD
```

#### Critical Pitfalls to Avoid

- **Do NOT use `cov_type="subsample"` on `Z_all[eval_indices]`**: `get_cov_matrix(..., cov_type="subsample")` divides by `len(array) = N_eval` (384) instead of `n_sub_total` (512), which silently inflates the covariance by `512 / 384 = 4/3`. Always pass `cov_type="normal"` with `volume_factor = target_volume_factor / n_sub_total`.
- **Hartlap only (no extra Percival `m_1`)**: Keeping `use_Hartlab=True` without additional `m_1` keeps the covariance estimator convention consistent with `mupack*` and `pca-*` pipelines.
- **Dimension check**: Ensure `N_eval > k + 2` before calling `get_cov_matrix(..., use_Hartlab=True)`.
- **Derived artifact contracts**: Record `"kl_cov_mode": "smooth_split"` and per-pair `"n_eval_subboxes"` inside `covariance_contract` of pair blocks, joint artifacts, and Cobaya payloads, and validate this contract when loading KL payloads/likelihoods so legacy same-covariance caches cannot be silently reused.

---

## 4. Downstream Project Migration Checklist (for Agents)

When adapting another project after syncing `LSS_python`:

1. **Search all KL call sites**: Locate every call to `Compressor(method='kl')`, `fit(..., X_noise=...)`, and every covariance builder handling `kl-*` variants (training scripts, pair-block/joint-artifact builders, Cobaya/MCMC payload builders, Fisher fitters, `no_bias` builders, likelihood loaders, and model-usability / cache-staleness checkers).
2. **Add a shared helper module** (modeled on `cov_bias_test/src/kl_smooth_split.py`) implementing `kl_split_indices`, `build_smoothed_kl_noise_cov`, `kl_training_noise`, `eval_split_covariance`, metadata validation (`load_kl_eval_config` / `kl_metadata_is_current`), and `kl_covariance_contract`.
3. **Update KL training entrypoints**: Replace `X_noise=...` with `cov_noise=C_train_smooth` from `kl_training_noise(noise_all, n_blocks=...)`, and write the split metadata into `training.json` / `selection.json`.
4. **Update KL covariance / payload / likelihood paths**:
   - Require valid `smooth_split` metadata before loading any KL model.
   - Compute projected KL covariance exclusively on `eval_indices` with `cov_type="normal"`, `use_Hartlab=True`, `volume_factor=volume_factor / n_sub_total`.
   - Record and validate `kl_cov_mode == "smooth_split"` in `covariance_contract` on saved blocks and MCMC payloads.
   - Ensure model-usability checks reject legacy KL models lacking current `smooth_split` metadata.
5. **Archive / invalidate legacy KL artifacts**: Old KL models (`kl_model.pkl`), compressed blocks, Fisher JSONs, MCMC payloads, and chains built under the same-covariance regime must be archived or removed before rerunning. If batch submission drivers only check file existence (and not `kl_cov_mode`), either archive old KL directories first or pass `--force`.
6. **Expected statistical behavior on synthetic `C_512`-drawn mocks**: If a project's test realizations are generated by projecting Gaussian draws directly through the same `N = 512` sub-box bank (such as `refit_nofix`), legacy raw-`C_512` KL benefited from matching the exact sample-noise eigenstructure of `C_512`. After migrating to `smooth_split`, wider 1-sigma intervals, lower FoM, higher payload condition number, and better agreement between cross-realization scatter and single-realization 1-sigma error bars are the expected, unbiased behavior.

---

## 5. Reference Implementation and Verification Summary

Reference implementation in `JT-2G/cov_bias_test`:

- Core split/smoothing helper: `src/kl_smooth_split.py`
- KL training: `src/pca_training.py`, `src/pca_training_com_mcf.py`
- Covariance / payload / likelihood validation: `src/mcf_com_joint.py`, `src/create_cobaya.py`, `src/create_cobaya_com_mcf.py`, `src/cobaya_likelihood.py`, `src/cobaya_likelihood_com_mcf.py`, `src/payload_cache.py`, `src/bestfit_fisher.py`, `src/layout.py`, `src/layout_com_mcf.py`, `src/run_cobaya_mcmc.py`, `src/run_cobaya_mcmc_com_mcf.py`, `src/run_batch_common.py`
- Unit tests: `tests/test_kl.py` (15 tests passing)

Observed end-to-end MCMC validation on 3-parameter joint MCF (`refit_nofix`, weights `(-0.3, 0.3, 1)`, 3 redshift pairs `83_97 / 88_108 / 94_118`, 11 realizations `sample000`–`sample010`, GetDist `ignore_rows=0.3`, equal weight per realization):

| Metric | Legacy `kl-lambda1` (raw `C_512`) | Migrated `kl-lambda1` (`smooth_split`) | Unbiased `pca-default` ref |
| --- | --- | --- | --- |
| Total compressed dim `k` | `152` (`58+51+43`) | `171` (`68+57+46`) | `112` (`44+36+32`) |
| Payload cov condition number | `1.033` | `8.869` | — |
| Pooled `FoM(w0, wa)` | `1543.5` | `333.2` | `188.3` |
| Single-sample mean `FoM(w0, wa)` | `2076.2 +/- 383.1` | `552.9 +/- 126.8` | `371.8 +/- 90.7` |
| Pooled 1-sigma half-widths (`Om / w0 / wa`) | `0.00546 / 0.00818 / 0.0906` | `0.01351 / 0.01441 / 0.2247` | `0.01651 / 0.02076 / 0.2947` |
| `med_scatter / single_std` (`Om / w0 / wa`) | `0.296 / 0.736 / 0.325` | `0.729 / 0.854 / 0.874` | `0.929 / 0.863 / 1.114` |
| 3D Mahalanobis `chi2` mean / median | `1.10 / 0.67` | `1.84 / 1.57` | `2.57 / 2.12` |
