# Periodic-box tpCF with analytic RR

The analytic-RR measurement of the two-point correlation function `xi(s, mu)`
in a periodic simulation box needs no random catalog. DD pairs are counted with
`Corrfunc.theory.DDsmu` through periodic pair counting; RR is the exact uniform
expectation for a periodic catalog. The estimator is

```
xi(s, mu) = DD / RR_analytic - 1.
```

No DR histogram and no Landy-Szalay terms are involved: taking uniform
expectations for DR and RR in Landy-Szalay reduces it to exactly this form.

| Entry | Pair counting | AP conversion | Random catalog |
|---|---|---|---|
| `bin/cal_MCF_box_analytic` | serial Corrfunc | no | none |
| `bin/cal_MCF_box_analytic_mpi` | MPI block tasks | no | none |
| `bin/cal_MCF_box_ap_analytic` | serial Corrfunc | yes | none |
| `bin/cal_MCF_box_ap_analytic_mpi` | MPI block tasks | yes | none |

All four entries share `LSS_python.tpcf_analytic_cli`. Like `cal_MCF_box`,
plain entries return the unweighted correlation xi by default and the
mark-weighted correlation W with `--with_weight`. The selected correlation is
stored in `tpCF`. The ratio (1 + W) / (1 + xi) is not computed separately.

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

## MPI usage

`bin/cal_MCF_box_analytic_mpi` distributes DD counting over MPI ranks with
`LSS_python.tpcf.run_tpCF_mpi`; RR stays analytic, so only DD tasks are
scheduled. Every rank must use the same arguments; `nthreads` is the OpenMP
thread count per rank. Rank zero reads the catalog, plans DD cache reuse, and
writes the result, matching the existing MPI CLI error/skip propagation.

```sh
mpiexec -n 4 python bin/cal_MCF_box_analytic_mpi data.npy 2 \
  --boxsize 900 --ngrids 3 \
  -smin 0 -smax 150 -sbin 150 -mubin 120 \
  --tpcf_filename results/tpCF_analytic_mpi.pkl --dd_filename results/DD.pkl
```

There is no `--periodic` flag: periodic boundaries are always on.

- `--ngrids` is required and accepts one value or three axis divisions. It must
  have at least three blocks along each axis, `smax <= min(boxsize / ngrids)`,
  and, as everywhere in this estimator, `smax < min(boxsize) / 2`.
- Block tasks count each unordered block pair once with the existing periodic
  neighbor stencil (including empty-block skipping). The summed `DDnpairs`
  histogram is exactly equal to serial counting; weighted sums (`DDwpairs`)
  agree only up to floating-point reduction order, the same as the existing
  Landy-Szalay MPI path.
- All other options follow the serial entry. `--dd_filename` caches and reuses
  DD across serial and MPI entries. Plain and AP caches are not interchangeable:
  beside boxsize, binning, periodic geometry and weight context, the AP geometry
  (`ap`) is part of the reuse check, so a DD cached for one cosmology cannot be
  silently reused by another entry or another AP conversion. MPI rank count,
  thread count and legal `ngrids` are not reuse obstacles.

## AP usage

`bin/cal_MCF_box_ap_analytic` applies Alcock-Paczyński conversion to the data
catalog and measures against the analytic RR of the transformed box. The
conversion is a per-axis linear scaling, which maps a uniform distribution to a
uniform distribution; analytic RR therefore uses the transformed three-axis
boxsize and the recomputed weights' normalization, replacing the random catalog
that the Landy-Szalay AP path converts alongside the data.

```sh
python bin/cal_MCF_box_ap_analytic data.npy 4 \
  --fiducial_values 0.3 -1.0 --modify_values 0.35 -1.0 --redshift 0.5 \
  --boxsize 900 \
  -smin 0 -smax 150 -sbin 150 -mubin 120 \
  --tpcf_filename results/tpCF_analytic_ap.pkl
```

Weighted AP measurement recomputes marks on the transformed periodic box
(same semantics as `cal_MCF_box_ap`):

```sh
python bin/cal_MCF_box_ap_analytic data.npy 4 \
  --fiducial_values 0.3 -1.0 --modify_values 0.35 -1.0 --redshift 0.5 \
  --boxsize 900 --with_weight --rho-fix-n 30 --weight-power 1 \
  --tpcf_filename results/tpCF_analytic_ap_w.pkl --dd_filename results/DD_ap.pkl
```

- `--fiducial_values` and `--modify_values` each take 2 or 3 values and must
  have equal length; `--redshift` and the scalar original `--boxsize` are
  required.
- `--with_weight` requires one of `--rho-fix-n K`, `--rho-fix-gn K` or
  `--rho-fix-r R` plus `--weight-power P`; `--no-divide-by-rho` applies only to
  `--rho-fix-gn`. There is no weight-token group in AP entries, matching
  `cal_MCF_box_ap`.
- AP entries have no `--periodic` flag: periodic boundaries are mandatory and
  `smax < min(transformed boxsize) / 2` is checked against the transformed box.
- AP metadata (`fiducial_values`, `modify_values`, `redshift`,
  `boxsize_original`, `boxsize_transformed`) is recorded in both DD cache and
  final measurement metadata.

`bin/cal_MCF_box_ap_analytic_mpi` combines both features. `--ngrids` obeys the
same minimum-three-blocks rule, with `smax <= min(transformed boxsize / ngrids)`
checked against the AP-transformed geometry:

```sh
mpiexec -n 4 python bin/cal_MCF_box_ap_analytic_mpi data.npy 2 \
  --fiducial_values 0.3 -1.0 --modify_values 0.35 -1.0 --redshift 0.5 \
  --boxsize 900 --ngrids 3 \
  --tpcf_filename results/tpCF_analytic_ap_mpi.pkl --dd_filename results/DD_ap.pkl
```

## Fast AP conversion

`LSS_python.AP.tpcf_convert_main_analytic` converts a plain analytic
measurement (source, measured in the fiducial frame) to a set of target
cosmologies without re-counting pairs. Only the DD channel is mapped (dense
area-overlap weights, or the simple route interpolating the dimensionless
`1 + xi = DD / RR_exact` field on the unchanged grid); the denominator is the
exact closed-form analytic RR on the target grid with the AP-scaled box
`L_B = L_A * (alpha_perp, alpha_perp, alpha_parallel)`, so
`xi' = M[DD] / RR_exact' - 1` matches a direct wrong-cosmology measurement
(`cal_MCF_box_ap_analytic`) up to re-binning discretisation. This is the
analytic counterpart of the Landy-Szalay `convert_tpcf` pipeline, which maps
DD, DR and RR channels; the LS pipeline is unchanged.

```python
from LSS_python.AP import tpcf_convert_main_analytic

converted = tpcf_convert_main_analytic(
    source, 0.3, -1.0, 0.35, -1.0, 0.5,
    "dense", assistant, smin_mapping=3.0, smax_mapping=60.0,
)
```

Or batch-convert with MPI through `bin/convert_tpcf_analytic`:

```sh
mpiexec -n 4 python bin/convert_tpcf_analytic source.pkl assistant.pkl \
  wrong_params.npy 0.3 -1.0 converted.pkl --redshift 0.5
```

- The source must be a plain periodic analytic result
  (`measurement_metadata.ap` is `None`, three-axis `boxsize`,
  `estimator == "dd_rr_analytic"`); AP-measured sources are rejected because
  composed transforms are not supported.
- Dense route: the assistant file is required and supplies the target grid
  (same `smax`); source and assistant grids must be uniform in s over
  `[0, smax]` and in mu over `[0, 1]`, matching the mapper's cell geometry.
  `smax` must stay below half of the AP-scaled shortest box side.
- Simple route: grid unchanged, `convert_method="simple"`; requires unit-width
  s binning starting at 0 (legacy kernel convention) and `smin_mapping` /
  `smax_mapping` such that inverse-mapped coordinates stay inside the source
  grid (out-of-grid mappings are rejected before the kernel runs). The legacy
  kernel point-interpolates its input without bin-volume scaling; the analytic
  route therefore interpolates the dimensionless `DD / RR_exact` field on the
  source grid and re-weights by the exact target-grid RR. Interpolating raw
  counts would otherwise bias `1 + xi` by a `(s1 / s2)^2 * V_B / V_A` factor
  (the LS route cancels that factor only because all three channels are
  interpolated together). The legacy coordinate interpolation still leaves its
  historical boundary and half-bin approximation, so dense remains the
  preferred route for production conversions.
- `smin_mapping` / `smax_mapping` keep the LS route's mapping-window
  semantics: target cells overlapping the window use the AP geometry, other
  cells use identity geometry.
- Converted results are `xismu_analytic` objects with exact target-grid RR
  counts, inherited `with_weight` channel and norm, target grid edges, and
  updated `measurement_metadata`: `boxsize` is the target box and `ap` records
  `fiducial_values` / `modify_values` (three-tuples with `wa` defaulting to
  0.0), `redshift`, `boxsize_original` and `boxsize_transformed`.
  `xismu_analytic.load` / `save` / `integrate_tpcf` work as for any analytic
  product. The CLI mirrors `convert_tpcf` (both branches use the dense route;
  2 vs 3 fiducial parameters chooses whether `wa` is passed).
- Re-binning near `smax` is clipped at the source grid edge: the top target
  bin loses pairs mapped from source separations above `smax`, so compare
  against forward measurements on interior bins.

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
    "weight_*": ...,                      # plain entries only
    "measurement_metadata": {..., "estimator": "dd_rr_analytic",
                             "periodic": True, "boxsize": ...,
                             "ap": ...},  # AP entries carry AP geometry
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
files (serial, MPI, and AP entries alike). It does not inherit from or alter
`xismu`, does not implement AP conversion transforms or CUTE input, and reads
AP measurement metadata as informational only (leaving `boxsize` as the
transformed three-axis box).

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

- Non-periodic pair counting is unavailable: periodic boundaries and
  `smax < min(boxsize) / 2` are mandatory.
- `smax >= min(boxsize) / 2` is rejected; wrap-corrected analytic RR is out of
  scope.
- `xismu_analytic` has no conversion methods of its own; fast AP conversion is
  provided separately by `tpcf_convert_main_analytic` / `bin/convert_tpcf_analytic`
  for plain fiducial measurements only (AP-measured sources are rejected).
- Existing `xismu.load` does not read these files because DR keys are absent.
