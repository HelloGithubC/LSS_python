# Periodic-box tpCF with analytic RR

`bin/cal_MCF_box_analytic` measures the two-point correlation function
`xi(s, mu)` in a periodic simulation box without a random catalog. DD pairs are
counted with `Corrfunc.theory.DDsmu` through
`LSS_python.tpcf.run_tpCF(..., periodic=True)`; RR is the exact uniform
expectation for a periodic catalog. The estimator is

```
xi(s, mu) = DD / RR_analytic - 1.
```

No DR histogram and no Landy-Szalay terms are involved: taking uniform
expectations for DR and RR in Landy-Szalay reduces it to exactly this form.

Like `cal_MCF_box`, this command returns the unweighted correlation xi by default
and the mark-weighted correlation W with `--with_weight`. The selected correlation
is stored in `tpCF`. The ratio (1 + W) / (1 + xi) is not computed separately.

## Analytic RR

For two independent uniform points the minimum-image separation vector is
uniform over the periodic box. When `smax < min(boxsize) / 2` the counting ball
lies completely inside the minimum-image box, so the expected pair count in an
`(s, mu)` bin is exact with no wrap corrections:

```
V_bin(s_i, mu_j) = (4 pi / 3) * delta_mu_j * (s_{i+1}^3 - s_i^3)
RR_analytic      = norm_d1d2 * V_bin / V_box
```

`mu` follows the standard `xi(s, mu)` convention of `DDsmu`: the absolute
cosine between the separation vector and the LOS (z) axis, so both hemispheres
contribute to the same bin. Corrfunc autocorrelation histograms count ordered
pairs (both directions, each self-pair once), so the pair normalization has no
extra factor of two. `norm_d1d2` is `N (N - 1)` for unweighted counting
and `(sum w)^2 - sum w^2` for pair-product weighted counting, matching the
`norm_d1d2` definition of `LSS_python.tpcf.cal_tpCF_from_pairs`.

Because periodic boundaries and `smax < min(boxsize) / 2` are required by
construction, the script has no `--periodic` flag, no non-periodic mode, and no
random-catalog options. Non-uniform separation bin edges are supported.

## Command-line usage

From the repository root:

```sh
python bin/cal_MCF_box_analytic data.npy 4 \
  --boxsize 900 --tpcf_filename results/tpCF_analytic.pkl \
  -smin 0 -smax 150 -sbin 150 -mubin 120
```

Weighted measurement with the shared mark pipeline (same options as
`cal_MCF_box`):

```sh
python bin/cal_MCF_box_analytic data_with_mark.npy 4 \
  --boxsize 900 780 660 \
  --with_weight \
  --tpcf_filename results/tpCF_analytic_w.pkl \
  --dd_filename results/DD.pkl
```

- Positional arguments: `data_filename`, `nthreads`.
- `--boxsize` is required and accepts one value or three axis lengths.
  `smax` must be strictly smaller than half the shortest box side.
- `--with_weight`, `--set_weight_to_one`, `--weight-method`, `--weight-power`,
  `--weight-token`, `--no-divide-by-rho` follow `cal_MCF_box`,
  `bin/weight_tokens` documentation and `doc/weight_tokens.md`.
- `--tpcf_filename` is required. An existing result file is skipped unless
  `-force` is given.
- `--dd_filename` is the optional DD pair cache: an existing compatible file is
  reused, a missing or forced file is computed and saved. Without
  `--dd_filename` no pair file is written and DD stays in memory.
- Analytic RR is determined by the catalog size, weights, boxsize and binning,
  so it is never written to disk. There are no `--rr_filename`, `--dr_filename`,
  `--save_dd_dr`, `--only_run_rr` or `--force_rr` options.

Running without arguments prints help and exits successfully. Cache conflicts
report the path, field, cached value, requested value and the `-force` hint, and
exit with status 1.

## Result dictionary and measurement metadata

The output is a joblib-saved dictionary with the `cal_tpCF_from_pairs` layout
minus the DR keys:

```python
{
    "with_weight": bool,
    "DDnpairs": (sbin, mubin) uint64,     # self-pairs handled at the s = 0 bin
    "RRnpairs": (sbin, mubin) float64,    # analytic expectation
    # added when with_weight is True:
    "DDwpairs": (sbin, mubin) float64,
    "RRwpairs": (sbin, mubin) float64,
    "sedges": (sbin + 1,), "muedges": (mubin + 1,),
    "sum_wd": float, "sum_wd2": float,    # equal to N when unweighted
    "sum_wr": None, "sum_wr2": None,      # no random catalog exists
    "norm_d1d2": float,                   # shared by DD and analytic RR
    "tpCF": (sbin, mubin) float64,        # xi
    "weight_*": ...,                      # attach_weight_metadata keys
    "measurement_metadata": {..., "estimator": "dd_rr_analytic",
                             "periodic": True, "boxsize": ...},
}
```

`DDnpairs[0, 0]` excludes the N self-pairs when `smin = 0`. The first s bin
`[0, ds)` has positive analytic RR volume, so `tpCF[0, 0]` follows the normal
ratio with self-pairs removed. Corrfunc `DDsmu` does not count exact
zero-separation pairs between distinct points, matching the existing
Landy-Szalay pipeline.

DD pair caches use the existing structured-array contract
(`LSS_python.tpcf_cache.build_pair_metadata`) with `pair_type="DD"`,
`periodic=True`, and no random input or random weight fields.

## `xismu_analytic` result object

`LSS_python.xismu.xismu_analytic` is an independent result object for these
files. It does not inherit from or alter `xismu` and does not implement AP
conversion or CUTE input.

```python
from LSS_python.xismu import xismu_analytic

obj = xismu_analytic.load("results/tpCF_analytic.pkl")
xi = obj.get_xis()
s, s2_xi = obj.integrate_tpcf(smin=6, smax=40, mumin=0, mumax=0.97, s_xis=True)
mu, xi_mu = obj.integrate_tpcf(smin=6, smax=40, intximu=True)
obj.save("results/tpCF_analytic_copy.pkl")
```

- `load` restores `sbin`, `mubin` and `smax` from the file's arrays and
  `sedges`. It validates `measurement_metadata.estimator == "dd_rr_analytic"`
  and `periodic is True` when metadata is present. A file without metadata that
  still contains Landy-Szalay fields (`DRnpairs`, `DRwpairs`, `norm_d1r2`,
  `norm_r1r2` or `DR`) is rejected. `deal_with_0s0mu=True` (default) only
  sanitizes degenerate zero-RR bins, which valid analytic results never
  contain; the first bin of a valid result is kept.
- `get_xis` returns `(DD - RR) / RR` on normalized counts; degenerate zero-RR
  bins are set to `0.0`.
- `integrate_tpcf` accepts the same arguments as `xismu.integrate_tpcf`
  (`smin`, `smax`, `mumin`, `mumax`, `s_xis`, `intximu`, `with_s2`, `mupack`,
  `is_norm`, `quick_return`, `remove_last_one`, `norm_method`, `eta`) with the
  DR terms removed: `xis_s = (sum DD - sum RR) / sum RR` and
  `Xis_need = (DD - RR) / RR`. Bin selection uses `searchsorted` on bin centers
  over `[lower, upper)`; if the requested s or mu range contains no bin center
  a `ValueError` is raised instead of silently returning other bins.
- `save(filename, with_weight=None)` reconstructs the same result-dictionary
  contract, preserving measurement metadata and weight metadata loaded from the
  input file. When `with_weight` is omitted it inherits the weight mode recorded
  by `load` (`self.with_weight`); an explicit boolean overrides it. Non-weighted
  `DDnpairs` are restored as exact non-negative integers (`uint64`) when
  possible.

The original `xismu` object now also records the loaded `with_weight` mode and
`xismu.save()` inherits it when `with_weight` is omitted; explicit `True` or
`False` keeps the previous behavior, and objects built in memory still default
to `True`.

## Limits

- MPI counting is not implemented for this estimator.
- `smax >= min(boxsize) / 2` is rejected; wrap-corrected analytic RR is out of
  scope.
- Existing `xismu.load` does not read these files because DR keys are absent.
