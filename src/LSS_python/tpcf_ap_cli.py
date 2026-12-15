#!/usr/bin/env python3
"""Measure the box correlation function after Alcock-Paczyński conversion."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np

from LSS_python.AP import snap_box_convert_main
from LSS_python.corrfunc import wrap_periodic_positions
from LSS_python.marks import create_drho, create_rho, create_rho_fix_r
from LSS_python.measurement_weights import (
    _scalar_mark, apply_mark_power, prepare_box_catalog,
)
from LSS_python.tpcf import cal_tpCF_from_pairs, run_tpCF
from LSS_python.tpcf_cache import (
    PAIR_TYPES, CacheMismatchError, build_measurement_metadata,
    build_pair_metadata, common_precision, file_identity, inspect_npy_info,
    plan_pair_cache, save_tpcf_result,
)


def parse_args(argv=None, *, mpi=False):
    parser = argparse.ArgumentParser(
        prog="cal_MCF_box_ap",
        description="Apply Alcock-Paczyński conversion to data and random catalogs, "
                    "then measure their two-point or marked correlation function.",
    )
    parser.add_argument("data_filename", help="Data .npy catalog with Cartesian coordinates")
    parser.add_argument("random_filename",
                        help="Random .npy catalog with Cartesian coordinates and optional weights")
    parser.add_argument("nthreads", type=int, help="Number of computation threads")

    ap = parser.add_argument_group("Alcock-Paczyński conversion")
    ap.add_argument("--fiducial_values", "-fid", nargs="+", type=float, required=True,
                    metavar="OMEGA_M W0 [WA]", help="Fiducial cosmology")
    ap.add_argument("--modify_values", "-mod", nargs="+", type=float, required=True,
                    metavar="OMEGA_M W0 [WA]", help="Modified cosmology")
    ap.add_argument("--redshift", "-z", type=float, required=True,
                    help="Redshift of the simulation snapshot")
    ap.add_argument("--boxsize", type=float, required=True, help="Original simulation box size")
    parser.add_argument("--periodic", action="store_true",
                        help="Use periodic pair-counting boundaries (AP marks are always periodic)")

    weights = parser.add_argument_group("Density weights")
    weights.add_argument("--with_weight", "-ww", action="store_true",
                         help="Recompute data marks (density or gradient) after AP and "
                              "use random catalog weights")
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

    parser.add_argument("-smin", type=float, default=0.0, help="Minimum separation (default: 0.0)")
    parser.add_argument("-smax", type=float, default=150.0, help="Maximum separation (default: 150.0)")
    parser.add_argument("-sbin", type=int, default=150, help="Number of separation bins (default: 150)")
    parser.add_argument("-mubin", type=int, default=120, help="Number of mu bins (default: 120)")
    parser.add_argument("--xyz_refine_factors", "-refine", nargs=3, type=int, default=[2, 2, 1],
                        help="Pair-counting refinement factors for x, y, z (default: 2 2 1)")

    parser.add_argument("--tpcf_filename", "-tpcf", type=Path, required=True,
                        help="Output file for the correlation function")
    parser.add_argument("--rr_filename", "-rr", type=Path, required=True,
                        help="Output/cached RR pair-count file")
    parser.add_argument("--dd_filename", "-dd", type=Path, help="DD pair-count cache file")
    parser.add_argument("--dr_filename", "-dr", type=Path, help="DR pair-count cache file")
    parser.add_argument("--save_dd_dr", "-savetemp", action="store_true",
                        help="Save newly computed DD and DR; requires --dd_filename and --dr_filename")
    parser.add_argument("-force", "-f", dest="force", action="store_true",
                        help="Recompute the correlation function, DD, and DR")
    parser.add_argument("--force_rr", "-forcerr", action="store_true", help="Recompute RR")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose output")

    if mpi:
        parser.add_argument("--ngrids", "-ngrids", nargs="+", type=int, required=True)

    if not (sys.argv[1:] if argv is None else argv):
        parser.print_help()
        parser.exit()
    args = parser.parse_args(argv)

    if args.save_dd_dr and (args.dd_filename is None or args.dr_filename is None):
        parser.error("--save_dd_dr requires --dd_filename and --dr_filename")

    if len(args.fiducial_values) != len(args.modify_values) or len(args.fiducial_values) not in (2, 3):
        parser.error("--fiducial_values and --modify_values must each have 2 or each have 3 values")

    if not args.divide_by_rho and (not args.with_weight or args.rho_fix_gn is None):
        parser.error("--no-divide-by-rho requires --with_weight with --rho-fix-gn K")
    if not np.isfinite(args.boxsize) or args.boxsize <= 0:
        parser.error("--boxsize must be finite and positive")
    if not np.isfinite(args.smin) or not np.isfinite(args.smax) or not 0 <= args.smin < args.smax:
        parser.error("separations must be finite and satisfy 0 <= smin < smax")
    if args.sbin <= 0 or args.mubin <= 0 or args.nthreads <= 0:
        parser.error("--sbin, --mubin, and nthreads must be positive integers")
    if len(args.xyz_refine_factors) != 3 or any(value <= 0 for value in args.xyz_refine_factors):
        parser.error("--xyz_refine_factors requires three positive integers")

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

    if mpi:
        if len(args.ngrids) not in (1, 3) or any(n <= 0 for n in args.ngrids):
            parser.error("--ngrids requires one or three positive integers")
        args.ngrids = np.broadcast_to(args.ngrids, (3,)).copy()
        min_blocks = 3 if args.periodic else 2
        if np.any(args.ngrids < min_blocks):
            parser.error(
                f"--ngrids requires at least {min_blocks} blocks along each axis "
                f"for {'periodic' if args.periodic else 'non-periodic'} MPI box counting"
            )
    return args


def prepare_ap_catalogs(args):
    data_catalog = prepare_box_catalog(np.load(args.data_filename))
    random_catalog = prepare_box_catalog(
        np.load(args.random_filename), with_weight=args.with_weight, is_data=False
    )

    from LSS_python.pair_counting import prepare_catalogs

    data_dtype, random_dtype = data_catalog.dtype, random_catalog.dtype
    data_catalog, random_catalog = prepare_catalogs(data_catalog, random_catalog)
    for name, old_dtype in ((args.data_filename, data_dtype), (args.random_filename, random_dtype)):
        if old_dtype != data_catalog.dtype:
            print(f"Warning: {name} promoted from {old_dtype} to {data_catalog.dtype}", flush=True)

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
    random_catalog[:, :3] = snap_box_convert_main(
        random_catalog[:, :3], omega_mf, w_f, omega_mm, w_m, args.redshift, args.boxsize,
        wa_f=wa_f, wa_m=wa_m,
    )
    # Keep the scaled box edge consistent with the stored positions: edge
    # points at boxsize_old are rounded to the catalog dtype when written
    # back, and a float64 edge can fall below them by one rounding step.
    boxsize_new = np.asarray(boxsize_new, dtype=data_catalog.dtype)
    if getattr(args, "periodic", False) and args.smax >= 0.5 * np.min(boxsize_new):
        raise ValueError("periodic smax must be strictly smaller than half the shortest AP-transformed box side")

    if args.with_weight:
        # Marks always use wrapped coordinates in the AP-transformed periodic
        # box, independently of the pair-counting boundary mode. Pair counting
        # retains the original AP coordinate array above.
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

    return data_catalog, random_catalog, boxsize_new


def _ap_weights_context(args):
    if not args.with_weight:
        return None, None
    if args.rho_fix_n is not None:
        method = f"n{args.rho_fix_n}"
    elif args.rho_fix_gn is not None:
        method = f"gn{args.rho_fix_gn}"
    else:
        method = f"r{args.rho_fix_r}"
    data_weights = {
        "mark_periodic": True,
        "mark_source": "recomputed_after_ap",
        "weight_method": method,
        "weight_power": float(args.weight_power),
        "gradient_divide_by_rho": (
            bool(args.divide_by_rho) if args.rho_fix_gn is not None else None
        ),
    }
    random_weights = {
        "set_weight_to_one": False,
        "source": "catalog",
    }
    return data_weights, random_weights


def _ap_boxsize(args, effective_dtype):
    omega_mf, w_f, *fiducial_wa = args.fiducial_values
    omega_mm, w_m, *modified_wa = args.modify_values
    wa_f = fiducial_wa[0] if fiducial_wa else 0.0
    wa_m = modified_wa[0] if modified_wa else 0.0
    empty = np.empty((0, 3), dtype=effective_dtype)
    _, boxsize_new = snap_box_convert_main(
        empty, omega_mf, w_f, omega_mm, w_m, args.redshift, args.boxsize,
        wa_f=wa_f, wa_m=wa_m, return_boxsize_new=True,
    )
    return np.asarray(boxsize_new, dtype=effective_dtype)


def _ap_metadata(args, boxsize_transformed):
    return {
        "fiducial_values": tuple(float(item) for item in args.fiducial_values),
        "modify_values": tuple(float(item) for item in args.modify_values),
        "redshift": float(args.redshift),
        "boxsize_original": float(args.boxsize),
        "boxsize_transformed": tuple(float(item) for item in boxsize_transformed),
    }


def build_ap_expected_metadata(args, *, mpi=False):
    """Resolve AP geometry and expected cache metadata without loading marks."""
    data_dtype, _ = inspect_npy_info(args.data_filename)
    random_dtype, _ = inspect_npy_info(args.random_filename)
    if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("catalogs must contain float32 or float64 values")
    if random_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("catalogs must contain float32 or float64 values")
    effective_dtype = common_precision(data_dtype, random_dtype)
    boxsize_transformed = _ap_boxsize(args, effective_dtype)
    if args.periodic and args.smax >= 0.5 * np.min(boxsize_transformed):
        raise ValueError("periodic smax must be strictly smaller than half the shortest AP-transformed box side")
    if mpi and args.smax > np.min(boxsize_transformed / np.asarray(args.ngrids)):
        raise ValueError("smax must not exceed the smallest AP-transformed block width")
    sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
    inputs = {
        "data": file_identity(args.data_filename, effective_dtype),
        "random": file_identity(args.random_filename, effective_dtype),
    }
    data_weights, random_weights = _ap_weights_context(args)
    ap = _ap_metadata(args, boxsize_transformed)
    context = {
        "ap": ap,
        "inputs": inputs,
        "data_weights": data_weights,
        "random_weights": random_weights,
    }
    expected = {
        name: build_pair_metadata(
            name, periodic=args.periodic, boxsize=boxsize_transformed,
            sedges=sedges, mubin=args.mubin, with_weight=args.with_weight,
            ap=ap, inputs=inputs, data_weights=data_weights,
            random_weights=random_weights,
        )
        for name in PAIR_TYPES
    }
    expected_tpcf = build_measurement_metadata(
        periodic=args.periodic, boxsize=boxsize_transformed,
        sedges=sedges, mubin=args.mubin, with_weight=args.with_weight,
        ap=ap, inputs=inputs, data_weights=data_weights,
        random_weights=random_weights,
    )
    return boxsize_transformed, sedges, expected, expected_tpcf, context


def main():
    args = parse_args()
    try:
        if args.tpcf_filename.exists() and not args.force:
            print(f"Correlation function result {args.tpcf_filename} exists, skipping")
            return 0
        transformed_box, sedges, expected, expected_tpcf, context = (
            build_ap_expected_metadata(args, mpi=False)
        )
        if args.verbose:
            print(f"Configuration: periodic pairs={args.periodic}, mark periodic=True, "
                  f"original box={args.boxsize}, effective box={np.asarray(transformed_box).tolist()}",
                  flush=True)
        pair_paths = {
            "DD": args.dd_filename,
            "DR": args.dr_filename,
            "RR": args.rr_filename,
        }
        state = plan_pair_cache(
            pair_paths, expected,
            force=args.force, force_rr=args.force_rr,
            save_dd_dr=args.save_dd_dr, only_run_rr=False,
            verbose=args.verbose,
        )
        if state.get("skip"):
            print(state["skip"], flush=True)
            return 0
        data_catalog, random_catalog, boxsize_new = prepare_ap_catalogs(args)
        print(f"Effective periodic box lengths: {np.asarray(boxsize_new).tolist()}")
        parts = list(state["parts"])
        counts = dict(state["counts"])
        if parts:
            print(f"Computing pair counts for {', '.join(parts)} using {args.nthreads} threads")
            pairs = run_tpCF(
                data_catalog, random_catalog, sedges, args.mubin, args.with_weight,
                parts, args.xyz_refine_factors, state["outputs"],
                args.nthreads, verbose=args.verbose,
                periodic=args.periodic, boxsize=np.asarray(boxsize_new),
                pair_metadata=context,
            )
            for name in parts:
                counts[name] = pairs[name]
        print("Computing the correlation function from pair counts")
        result = cal_tpCF_from_pairs(
            counts["DD"], counts["DR"], counts["RR"], data_catalog, random_catalog,
            args.sbin, args.mubin, args.with_weight,
            dd_weighted=args.with_weight if "DD" in parts else None,
            dr_weighted=args.with_weight if "DR" in parts else None,
            rr_weighted=args.with_weight if "RR" in parts else None,
        )
        print(f"Saving the correlation function to {args.tpcf_filename}")
        save_tpcf_result(args.tpcf_filename, result, expected_tpcf)
        return 0
    except CacheMismatchError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
