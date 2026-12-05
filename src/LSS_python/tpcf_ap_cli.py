#!/usr/bin/env python3
"""Measure the box correlation function after Alcock-Paczyński conversion."""

import argparse
import math
from pathlib import Path
import sys

import joblib
import numpy as np

from LSS_python.AP import snap_box_convert_main
from LSS_python.marks import create_drho, create_rho, create_rho_fix_r
from LSS_python.measurement_weights import (
    _scalar_mark, apply_mark_power, prepare_box_catalog,
)
from LSS_python.tpcf import cal_tpCF_from_pairs, run_tpCF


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

    if args.with_weight:
        if args.rho_fix_n is not None:
            print(f"Recomputing density after AP with k={args.rho_fix_n}")
            density_boxsize = np.broadcast_to(boxsize_new, (3,)).copy()
            raw_mark = create_rho(data_catalog, boxsize=density_boxsize, k=args.rho_fix_n,
                                  nthreads=args.nthreads)
        elif args.rho_fix_gn is not None:
            print(f"Recomputing density gradient after AP with k={args.rho_fix_gn}")
            density_boxsize = np.broadcast_to(boxsize_new, (3,)).copy()
            rho, drho = create_drho(data_catalog, boxsize=density_boxsize,
                                    k=args.rho_fix_gn, nthreads=args.nthreads)
            raw_mark = _scalar_mark(
                np.column_stack((rho, drho)), f"gn{args.rho_fix_gn}", 0,
                divide_by_rho=args.divide_by_rho,
            )
        else:
            print(f"Recomputing density after AP with r={args.rho_fix_r}")
            raw_mark = create_rho_fix_r(data_catalog, boxsize=boxsize_new, r=args.rho_fix_r,
                                        nthreads=args.nthreads, verbose=args.verbose)
        print(f"Applying weight power: raw_mark**{args.weight_power}")
        data_catalog = np.column_stack((data_catalog, apply_mark_power(raw_mark, args.weight_power)))

    return data_catalog, random_catalog, boxsize_new


def main():
    args = parse_args()
    if args.tpcf_filename.exists() and not args.force:
        print(f"Correlation function result {args.tpcf_filename} exists, skipping")
        return
    data_catalog, random_catalog, _ = prepare_ap_catalogs(args)
    args.tpcf_filename.parent.mkdir(parents=True, exist_ok=True)

    pair_paths = {"RR": args.rr_filename, "DD": args.dd_filename, "DR": args.dr_filename}
    cached_pairs = {}
    run_parts = []
    output_dict = {}
    for part, path in pair_paths.items():
        force = args.force_rr if part == "RR" else args.force
        if path is not None and path.exists() and not force:
            print(f"Loading existing {part} from {path}")
            cached_pairs[part] = joblib.load(path)
        else:
            run_parts.append(part)
            if part == "RR" or args.save_dd_dr:
                path.parent.mkdir(parents=True, exist_ok=True)
                output_dict[part] = path

    if run_parts:
        sedges = np.linspace(args.smin, args.smax, args.sbin + 1)
        print(f"Computing pair counts for {', '.join(run_parts)} using {args.nthreads} threads")
        pairs = run_tpCF(
            data_catalog, random_catalog, sedges, args.mubin, args.with_weight, run_parts,
            args.xyz_refine_factors, output_dict, args.nthreads, verbose=args.verbose,
        )
        pairs.update(cached_pairs)
    else:
        pairs = cached_pairs

    print("Computing the correlation function from pair counts")
    result = cal_tpCF_from_pairs(
        pairs["DD"], pairs["DR"], pairs["RR"], data_catalog, random_catalog,
        args.sbin, args.mubin, args.with_weight,
        dd_weighted=args.with_weight if "DD" in run_parts else None,
        dr_weighted=args.with_weight if "DR" in run_parts else None,
        rr_weighted=args.with_weight if "RR" in run_parts else None,
    )
    print(f"Saving the correlation function to {args.tpcf_filename}")
    joblib.dump(result, args.tpcf_filename)


