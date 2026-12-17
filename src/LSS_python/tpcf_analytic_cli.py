#!/usr/bin/env python3
"""Shared command-line workflow for periodic-box analytic-RR measurements.

The four analytic entries share this module: serial/MPI and plain/AP-transformed
measurements all compute ``xi(s, mu) = DD / RR_analytic - 1``. No random
catalog is read and DR is not involved; periodic pair counting with
``smax < min(effective_box) / 2`` is mandatory by construction. Plain entries
keep the weight-token pipeline; AP entries recompute data marks on the
transformed periodic box, matching the existing Landy-Szalay AP semantics.
"""

import argparse
import math
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np

from .AP import snap_box_convert_main
from .corrfunc import wrap_periodic_positions
from .marks import create_drho, create_rho, create_rho_fix_r
from .measurement_weights import (
    _scalar_mark, apply_mark_power, attach_weight_metadata, prepare_box_catalog,
)
from .tpcf import cal_tpCF_analytic_from_DD, run_tpCF
from .tpcf_ap_cli import _ap_boxsize, _ap_metadata, _ap_weights_context
from .tpcf_cache import (
    CacheMismatchError, build_analytic_expected_metadata, build_measurement_metadata,
    build_pair_metadata, check_pair_cache, file_identity, inspect_npy_info,
    plan_pair_cache, save_tpcf_result,
)
from .weight_token import (
    add_measurement_weight_arguments, resolve_measurement_weights,
)

__all__ = [
    "parse_args", "read_data", "prepare_plain_catalogs", "prepare_ap_catalogs",
    "build_analytic_ap_expected_metadata", "prepare_run_plain", "prepare_run_ap",
    "print_configuration", "main_plain", "main_ap",
]


def read_data(filename, weight_set_one=False, with_weight=False, *,
              method="n30", power=1.0, require_weight=False,
              divide_by_rho=True):
    """Load raw Cartesian marks and apply the data power once."""
    return prepare_box_catalog(
        np.load(filename, allow_pickle=False), with_weight=with_weight,
        weight_set_one=weight_set_one, method=method, power=power,
        is_data=True, require_weight=require_weight,
        divide_by_rho=divide_by_rho,
    )


def prepare_plain_catalogs(args):
    """Load the plain-entry data catalog with the weight-token pipeline."""
    return read_data(
        args.data_filename, weight_set_one=args.set_weight_to_one,
        with_weight=args.with_weight, method=args.weight_method,
        power=args.weight_pow, require_weight=args.weight_method_explicit,
        divide_by_rho=args.divide_by_rho,
    )


def prepare_ap_catalogs(args):
    """Apply AP conversion to the data positions and recompute marks.

    Data marks always use wrapped coordinates in the AP-transformed periodic
    box; pair counting retains the transformed coordinate array. Returns the
    prepared data catalog (4 columns when weighted) and the transformed box.
    """
    data_catalog = prepare_box_catalog(np.load(args.data_filename, allow_pickle=False))
    omega_mf, w_f, *fiducial_wa = args.fiducial_values
    omega_mm, w_m, *modified_wa = args.modify_values
    wa_f = fiducial_wa[0] if fiducial_wa else 0.0
    wa_m = modified_wa[0] if modified_wa else 0.0

    print(f"Applying AP conversion from {args.fiducial_values} to {args.modify_values} "
          f"at z={args.redshift} with boxsize={args.boxsize}")
    data_catalog[:, :3], boxsize_new = snap_box_convert_main(
        data_catalog[:, :3], omega_mf, w_f, omega_mm, w_m, args.redshift, args.boxsize,
        wa_f=wa_f, wa_m=wa_m, return_boxsize_new=True,
    )
    # Keep the scaled box edge consistent with the stored positions.
    boxsize_new = np.asarray(boxsize_new, dtype=data_catalog.dtype)
    if args.smax >= 0.5 * np.min(boxsize_new):
        raise ValueError("periodic smax must be strictly smaller than half the shortest AP-transformed box side")

    if args.with_weight:
        density_boxsize = np.broadcast_to(boxsize_new, (3,)).copy()
        mark_catalog = wrap_periodic_positions(data_catalog, density_boxsize)
        mark_positions = np.ascontiguousarray(mark_catalog[:, :3])
        if args.rho_fix_n is not None:
            print(f"Recomputing density after AP with k={args.rho_fix_n}")
            raw_mark = create_rho(mark_positions, boxsize=density_boxsize, k=args.rho_fix_n,
                                  nthreads=args.nthreads)
        elif args.rho_fix_gn is not None:
            print(f"Recomputing density gradient after AP with k={args.rho_fix_gn}")
            rho, drho = create_drho(mark_positions, boxsize=density_boxsize,
                                    k=args.rho_fix_gn, nthreads=args.nthreads)
            raw_mark = _scalar_mark(
                np.column_stack((rho, drho)), f"gn{args.rho_fix_gn}", 0,
                divide_by_rho=args.divide_by_rho,
            )
        else:
            print(f"Recomputing density after AP with r={args.rho_fix_r}")
            raw_mark = create_rho_fix_r(mark_positions, boxsize=boxsize_new,
                                        r=args.rho_fix_r, nthreads=args.nthreads,
                                        verbose=args.verbose)
        print(f"Applying weight power: raw_mark**{args.weight_power}")
        data_catalog = np.column_stack((data_catalog, apply_mark_power(raw_mark, args.weight_power)))

    return data_catalog, boxsize_new


def build_analytic_ap_expected_metadata(args, sedges):
    """Resolve AP geometry and expected analytic metadata without loading marks."""
    data_dtype, _ = inspect_npy_info(args.data_filename)
    if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("catalogs must contain float32 or float64 values")
    boxsize_transformed = _ap_boxsize(args, data_dtype)
    if args.smax >= 0.5 * np.min(boxsize_transformed):
        raise ValueError("periodic smax must be strictly smaller than half the shortest AP-transformed box side")
    ngrids = getattr(args, "ngrids", None)
    if ngrids is not None and args.smax > np.min(np.asarray(boxsize_transformed, dtype=float) / np.asarray(ngrids)):
        raise ValueError("smax must not exceed the smallest AP-transformed block width")
    inputs = {"data": file_identity(args.data_filename, data_dtype), "random": None}
    data_weights, _ = _ap_weights_context(args)
    ap = _ap_metadata(args, boxsize_transformed)
    context = {
        "ap": ap,
        "inputs": inputs,
        "data_weights": data_weights,
        "random_weights": None,
    }
    expected_dd = build_pair_metadata(
        "DD", periodic=True, boxsize=boxsize_transformed, sedges=sedges,
        mubin=args.mubin, with_weight=args.with_weight, ap=ap,
        inputs=inputs, data_weights=data_weights, random_weights=None,
    )
    expected_tpcf = build_measurement_metadata(
        periodic=True, boxsize=boxsize_transformed, sedges=sedges, mubin=args.mubin,
        with_weight=args.with_weight, ap=ap, inputs=inputs,
        data_weights=data_weights, random_weights=None,
        estimator="dd_rr_analytic",
    )
    return boxsize_transformed, expected_dd, expected_tpcf, context


def _plan_analytic_dd_cache(args, expected_dd, context, expected_tpcf):
    """Plan DD cache reuse and save outputs for one analytic measurement."""
    print("[1/4] Checking cached results ...", flush=True)
    state = plan_pair_cache(
        {"DD": args.dd_filename, "DR": None, "RR": None},
        {"DD": expected_dd},
        force=args.force, force_rr=False,
        save_dd_dr=args.dd_filename is not None,
        only_run_rr=False, verbose=args.verbose, pair_types=("DD",),
    )
    state.setdefault("skip", None)
    state["metadata_context"] = context
    state["tpcf_metadata"] = expected_tpcf
    return state


def prepare_run_plain(args):
    """On root, plan cache reuse and load the plain-entry catalog for MPI runs."""
    sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
    if args.tpcf_filename.exists() and not args.force:
        return {
            "data": None, "random": None, "counts": {}, "parts": [], "outputs": {},
            "skip": f"tpCF result {args.tpcf_filename} exists, skipping",
        }
    expected_dd, expected_tpcf, context = build_analytic_expected_metadata(args, sedges)
    state = _plan_analytic_dd_cache(args, expected_dd, context, expected_tpcf)
    state["boxsize"] = args.boxsize
    print("[2/4] Loading catalog ...", flush=True)
    state["data"] = prepare_plain_catalogs(args)
    state["random"] = None
    if args.with_weight:
        print(f"Weight token: {args.weight_token}; raw data mark is powered once")
    return state


def prepare_run_ap(args):
    """On root, plan cache reuse and serve the AP-transformed catalog for MPI runs."""
    sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
    if args.tpcf_filename.exists() and not args.force:
        return {
            "data": None, "random": None, "counts": {}, "parts": [], "outputs": {},
            "skip": f"tpCF result {args.tpcf_filename} exists, skipping",
        }
    # Boundary checks live in build_analytic_ap_expected_metadata (pre-flight,
    # including the MPI block-width rule) and prepare_ap_catalogs (its own
    # transformed box output); callers do not re-validate them.
    _, expected_dd, expected_tpcf, context = (
        build_analytic_ap_expected_metadata(args, sedges)
    )
    state = _plan_analytic_dd_cache(args, expected_dd, context, expected_tpcf)
    print("[2/4] Loading and AP-converting catalog ...", flush=True)
    started = perf_counter()
    data_catalog, boxsize_new = prepare_ap_catalogs(args)
    boxsize_new = np.broadcast_to(np.asarray(boxsize_new, dtype=float), (3,))
    state["data"] = data_catalog
    state["random"] = None
    state["boxsize"] = boxsize_new
    print(f"Effective periodic box lengths: {boxsize_new.tolist()}", flush=True)
    if args.verbose:
        print(f"       catalog ready: data shape={data_catalog.shape}, "
              f"AP-scaled boxsize={boxsize_new.tolist()}, "
              f"block widths={(boxsize_new / np.asarray(args.ngrids)).tolist()}, "
              f"elapsed={perf_counter() - started:.2f}s", flush=True)
    return state


def print_configuration(args, nranks):
    """Print the run configuration on root before catalog loading."""
    ap = hasattr(args, "fiducial_values")
    if ap:
        data_dtype, _ = inspect_npy_info(args.data_filename)
        if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
            data_dtype = np.dtype("float64")
        effective_box = _ap_boxsize(args, data_dtype)
    else:
        effective_box = args.boxsize
    effective_box = np.broadcast_to(np.asarray(effective_box, dtype=float), (3,))
    ngrids = np.asarray(args.ngrids, dtype=float)
    rows = [
        ("mode", "analytic DD -> tpCF"),
        ("data", args.data_filename),
        ("MPI ranks", nranks),
        ("threads per rank", args.nthreads),
        ("periodic pairs", True),
        ("mark periodic", True),
        ("boxsize", args.boxsize if ap else np.asarray(args.boxsize).tolist()),
        ("effective box", effective_box.tolist()),
        ("ngrids", ngrids.astype(int).tolist()),
        ("block widths", (effective_box / ngrids).tolist()),
        ("s range / bins", f"[{args.smin}, {args.smax}] / {args.sbin}"),
        ("mu bins", args.mubin),
        ("with_weight", args.with_weight),
    ]
    if ap:
        if args.rho_fix_n is not None:
            density = f"rho-fix-n {args.rho_fix_n}"
        elif args.rho_fix_gn is not None:
            density = f"rho-fix-gn {args.rho_fix_gn}"
        else:
            density = f"rho-fix-r {args.rho_fix_r}"
        rows.extend([
            ("fiducial", args.fiducial_values),
            ("modified", args.modify_values),
            ("redshift", args.redshift),
            ("weight power", args.weight_power if args.with_weight else "-"),
            ("density", density),
        ])
    else:
        rows.extend([
            ("weight_set_one", args.with_weight and args.set_weight_to_one),
            ("weight_pow", args.weight_pow),
            ("weight_token", args.weight_token),
        ])
    rows.extend([
        ("refine factors", args.xyz_refine_factors),
        ("DD cache", args.dd_filename),
        ("tpCF output", args.tpcf_filename),
        ("force DD/tpCF", args.force),
    ])
    print("=" * 60, flush=True)
    print("MPI box analytic two-point correlation calculation", flush=True)
    for name, value in rows:
        print(f"  {name:20s}: {value}", flush=True)
    print("=" * 60, flush=True)


def _parse_arguments(argv, prog, mpi, ap):
    plain_desc = (
        "Compute the periodic-box two-point correlation function with optional mark weights "
        "xi(s, mu) = DD / RR_analytic - 1 without a random catalog"
    )
    if ap:
        plain_desc += " after Alcock-Paczyński conversion"
    if mpi:
        plain_desc += " using MPI-distributed Corrfunc block tasks"

    usage = f"%(prog)s data_filename nthreads"
    if ap:
        usage += (" --fiducial_values OMEGA_M W0 [WA] --modify_values OMEGA_M W0 [WA]"
                  " --redshift Z --boxsize L")
    else:
        usage += " --boxsize L [Ly Lz]"
    if mpi:
        usage += " --ngrids N [Ny Nz]"
    usage += " --tpcf_filename FILE [options]"

    parser = argparse.ArgumentParser(prog=prog, usage=usage, description=plain_desc)
    parser.add_argument(
        "data_filename",
        help="Data .npy: xyz, optionally one scalar mark or gn rho plus three gradient components"
             if not ap else "Data .npy catalog with Cartesian coordinates",
        type=str,
    )
    parser.add_argument(
        "nthreads",
        help="Number of threads for parallel computation" if not mpi
             else "OpenMP threads per MPI rank",
        type=int,
    )
    if ap:
        ap_group = parser.add_argument_group("Alcock-Paczyński conversion")
        ap_group.add_argument("--fiducial_values", "-fid", nargs="+", type=float, required=True,
                              metavar="OMEGA_M W0 [WA]", help="Fiducial cosmology")
        ap_group.add_argument("--modify_values", "-mod", nargs="+", type=float, required=True,
                              metavar="OMEGA_M W0 [WA]", help="Modified cosmology")
        ap_group.add_argument("--redshift", "-z", type=float, required=True,
                              help="Redshift of the simulation snapshot")
        parser.add_argument("--boxsize", "-boxsize", type=float, required=True,
                            help="Original simulation box size")

        weights = parser.add_argument_group("Density weights")
        weights.add_argument("--with_weight", "-ww", action="store_true",
                             help="Recompute data marks (density or gradient) after AP")
        density = weights.add_mutually_exclusive_group()
        density.add_argument("--rho-fix-n", type=int, metavar="K",
                             help="Recompute density using K nearest neighbors")
        density.add_argument("--rho-fix-gn", type=int, metavar="K",
                             help="Recompute the density gradient magnitude using K nearest neighbors")
        density.add_argument("--rho-fix-r", type=float, metavar="R",
                             help="Recompute density within radius R in AP coordinates")
        weights.add_argument("--no-divide-by-rho", dest="divide_by_rho", action="store_false",
                             help="Use the raw gradient magnitude instead of magnitude/rho "
                                  "(--rho-fix-gn with --with_weight only)")
        weights.add_argument("--weight-power", "-weipow", type=float, metavar="P",
                             help="Use recomputed data density raised to P (required with --with_weight)")
    else:
        parser.add_argument("--with_weight", "-ww", action="store_true",
                            help="Use data marks (gn norm/rho by default)")
        parser.add_argument("--set_weight_to_one", "-weightone", action="store_true",
                            help="Force weights to 1.0 (valid only with --with_weight)")
        add_measurement_weight_arguments(parser)
        parser.add_argument("--boxsize", "-boxsize", nargs="+", type=float, required=True,
                            help="Required box length(s): one value or three axis lengths; "
                                 "periodic counting requires smax < half the shortest side")

    parser.add_argument("-smin", type=float, default=0.0,
                        help="Minimum separation (default: 0.0)")
    parser.add_argument("-smax", type=float, default=150.0,
                        help="Maximum separation (default: 150.0)")
    parser.add_argument("-sbin", type=int, default=150,
                        help="Number of separation bins (default: 150)")
    parser.add_argument("-mubin", type=int, default=120,
                        help="Number of mu (cosine of angle to LOS) bins (default: 120)")
    parser.add_argument("--xyz_refine_factors", "-refine", nargs=3, type=int,
                        default=[2, 2, 1],
                        help="Refinement factors for x, y, z in pair counting (default: [2, 2, 1])")
    parser.add_argument("--tpcf_filename", "-tpcf", type=Path, required=True,
                        help="Output filename for the tpCF result")
    parser.add_argument("--dd_filename", "-dd", type=Path, default=None,
                        help="Optional DD pair-count cache: reused if valid, saved when recomputed")
    parser.add_argument("-force", "-f", action="store_true",
                        help="Force re-computation of tpCF and DD even if outputs exist")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose output during computation")
    if mpi:
        parser.add_argument("--ngrids", "-ngrids", nargs="+", type=int, required=True,
                            help="One grid division or three axis divisions; periodic MPI counting "
                                 "requires at least 3 blocks per axis and smax <= min(effective box/ngrids)")

    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        parser.print_help()
        return None
    args = parser.parse_args(arguments)

    if args.nthreads <= 0:
        parser.error("nthreads must be a positive integer")
    if args.sbin <= 0 or args.mubin <= 0:
        parser.error("--sbin and --mubin must be positive integers")
    if not np.isfinite(args.smin) or not np.isfinite(args.smax) or not 0 <= args.smin < args.smax:
        parser.error("separations must be finite and satisfy 0 <= smin < smax")
    if len(args.xyz_refine_factors) != 3 or any(value <= 0 for value in args.xyz_refine_factors):
        parser.error("--xyz_refine_factors requires three positive integers")

    if ap:
        if len(args.fiducial_values) != len(args.modify_values) or len(args.fiducial_values) not in (2, 3):
            parser.error("--fiducial_values and --modify_values must each have 2 or each have 3 values")
        if not args.divide_by_rho and (not args.with_weight or args.rho_fix_gn is None):
            parser.error("--no-divide-by-rho requires --with_weight with --rho-fix-gn K")
        if not np.isfinite(args.boxsize) or args.boxsize <= 0:
            parser.error("--boxsize must be finite and positive")
        if args.with_weight:
            if args.weight_power is None:
                parser.error("--weight-power is required with --with_weight")
            if not math.isfinite(args.weight_power):
                parser.error("--weight-power must be finite")
            if args.rho_fix_n is None and args.rho_fix_gn is None and args.rho_fix_r is None:
                parser.error("--with_weight requires one of --rho-fix-n K, --rho-fix-gn K, or --rho-fix-r R")
            if args.rho_fix_n is not None and args.rho_fix_n <= 0:
                parser.error("--rho-fix-n must be a positive integer")
            if args.rho_fix_gn is not None and args.rho_fix_gn <= 0:
                parser.error("--rho-fix-gn must be a positive integer")
            if args.rho_fix_r is not None and (not math.isfinite(args.rho_fix_r) or args.rho_fix_r <= 0):
                parser.error("--rho-fix-r must be finite and positive")
        elif any(value is not None for value in (args.weight_power, args.rho_fix_n, args.rho_fix_gn, args.rho_fix_r)):
            parser.error("--weight-power, --rho-fix-n, --rho-fix-gn, and --rho-fix-r require --with_weight")
        # Resolve the AP-transformed geometry for early range checks.
        try:
            data_dtype, _ = inspect_npy_info(args.data_filename)
        except OSError:
            data_dtype = np.dtype("float64")
        if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
            data_dtype = np.dtype("float64")
        effective_box = _ap_boxsize(args, data_dtype)
        if args.smax >= 0.5 * np.min(effective_box):
            parser.error("periodic smax must be strictly smaller than half the shortest AP-transformed box side")
    else:
        if len(args.boxsize) not in (1, 3):
            parser.error("--boxsize requires one or three values")
        box = np.asarray(args.boxsize, dtype=np.float64)
        if len(box) == 1:
            box = np.repeat(box, 3)
        if np.any(~np.isfinite(box)) or np.any(box <= 0):
            parser.error("--boxsize must contain finite positive lengths")
        args.boxsize = box
        if args.smax >= 0.5 * np.min(args.boxsize):
            parser.error("periodic smax must be strictly smaller than half the shortest box side")
        resolve_measurement_weights(args, parser)
        effective_box = args.boxsize

    if mpi:
        if len(args.ngrids) not in (1, 3) or any(n <= 0 for n in args.ngrids):
            parser.error("--ngrids requires one or three positive integers")
        args.ngrids = np.broadcast_to(args.ngrids, (3,)).copy()
        if np.any(args.ngrids < 3):
            parser.error(
                "--ngrids requires at least 3 blocks along each axis for periodic MPI box counting"
            )
        if args.smax > np.min(np.asarray(effective_box, dtype=float) / np.asarray(args.ngrids)):
            parser.error(
                "smax must not exceed the smallest block width (effective box / ngrids)"
                if not ap else
                "smax must not exceed the smallest AP-transformed block width"
            )

    # Periodic boundaries are a construction premise of the analytic estimator.
    args.periodic = True
    return args


def parse_args(argv=None, *, prog="cal_MCF_box_analytic", mpi=False, ap=False):
    """Parse and validate analytic-measurement arguments.

    Returns None after printing help when called without arguments.
    """
    return _parse_arguments(argv, prog, mpi, ap)


def main_plain(argv=None):
    """Run a serial plain analytic-RR measurement."""
    args = parse_args(argv, prog="cal_MCF_box_analytic", mpi=False, ap=False)
    if args is None:
        return 0
    sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
    if args.verbose:
        box_text = np.asarray(args.boxsize).tolist()
        print(f"Configuration: periodic pairs=True, analytic RR=True, "
              f"effective box={box_text}", flush=True)
    try:
        if args.tpcf_filename.exists() and not args.force:
            print(f"tpCF result {args.tpcf_filename} exists, skipping", flush=True)
            return 0
        expected_dd, expected_tpcf, context = build_analytic_expected_metadata(args, sedges)
        data_catalog = prepare_plain_catalogs(args)
        if args.with_weight:
            print(f"Weight token: {args.weight_token}; raw data mark is powered once")
        dd_reused = args.dd_filename is not None and args.dd_filename.exists() and not args.force
        if dd_reused:
            print(f"Loading existing DD from {args.dd_filename}", flush=True)
            dd_result = joblib.load(args.dd_filename)
            check_pair_cache(
                dd_result, expected_dd, filename=args.dd_filename,
                force_hint="-force",
            )
        else:
            if args.verbose:
                reason = "forced recomputation" if args.force else "cache missing or disabled"
                print(f"       DD: {reason}; "
                      f"save={args.dd_filename or 'disabled'}", flush=True)
            print(f"Computing DD pair counts using {args.nthreads} threads", flush=True)
            outputs = {} if args.dd_filename is None else {"DD": args.dd_filename}
            result_dict = run_tpCF(
                data_catalog, None, sedges, args.mubin, args.with_weight,
                ["DD"], args.xyz_refine_factors, outputs,
                args.nthreads, verbose=args.verbose,
                periodic=True, boxsize=args.boxsize, pair_metadata=context,
            )
            dd_result = result_dict["DD"]

        print("Computing tpCF from DD and analytic RR...")
        tpCF_result = cal_tpCF_analytic_from_DD(
            dd_result, data_catalog, args.sbin, args.mubin, args.boxsize,
            args.with_weight,
            dd_weighted=args.with_weight if not dd_reused else None,
        )
        print(f"Saving tpCF result to {args.tpcf_filename}")
        attach_weight_metadata(tpCF_result, args)
        save_tpcf_result(args.tpcf_filename, tpCF_result, expected_tpcf)
        print("Done!")
        return 0
    except CacheMismatchError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1


def main_ap(argv=None):
    """Run a serial AP-transformed analytic-RR measurement."""
    args = parse_args(argv, prog="cal_MCF_box_ap_analytic", mpi=False, ap=True)
    if args is None:
        return 0
    sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
    try:
        if args.tpcf_filename.exists() and not args.force:
            print(f"tpCF result {args.tpcf_filename} exists, skipping", flush=True)
            return 0
        transformed_box, expected_dd, expected_tpcf, context = (
            build_analytic_ap_expected_metadata(args, sedges)
        )
        if args.verbose:
            print(f"Configuration: periodic pairs=True, mark periodic=True, analytic RR=True, "
                  f"original box={args.boxsize}, "
                  f"effective box={np.asarray(transformed_box).tolist()}", flush=True)
        dd_reused = args.dd_filename is not None and args.dd_filename.exists() and not args.force
        if dd_reused:
            print(f"Loading existing DD from {args.dd_filename}", flush=True)
            dd_result = joblib.load(args.dd_filename)
            check_pair_cache(
                dd_result, expected_dd, filename=args.dd_filename,
                force_hint="-force",
            )
        else:
            if args.verbose:
                reason = "forced recomputation" if args.force else "cache missing or disabled"
                print(f"       DD: {reason}; "
                      f"save={args.dd_filename or 'disabled'}", flush=True)
        data_catalog, boxsize_new = prepare_ap_catalogs(args)
        boxsize_eff = np.broadcast_to(np.asarray(boxsize_new, dtype=float), (3,))
        print(f"Effective periodic box lengths: {boxsize_eff.tolist()}")
        if not dd_reused:
            print(f"Computing DD pair counts using {args.nthreads} threads", flush=True)
            outputs = {} if args.dd_filename is None else {"DD": args.dd_filename}
            result_dict = run_tpCF(
                data_catalog, None, sedges, args.mubin, args.with_weight,
                ["DD"], args.xyz_refine_factors, outputs,
                args.nthreads, verbose=args.verbose,
                periodic=True, boxsize=boxsize_eff, pair_metadata=context,
            )
            dd_result = result_dict["DD"]
        print("Computing tpCF from DD and analytic RR...")
        tpCF_result = cal_tpCF_analytic_from_DD(
            dd_result, data_catalog, args.sbin, args.mubin, boxsize_eff,
            args.with_weight,
            dd_weighted=args.with_weight if not dd_reused else None,
        )
        print(f"Saving tpCF result to {args.tpcf_filename}")
        save_tpcf_result(args.tpcf_filename, tpCF_result, expected_tpcf)
        print("Done!")
        return 0
    except CacheMismatchError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main_plain())
