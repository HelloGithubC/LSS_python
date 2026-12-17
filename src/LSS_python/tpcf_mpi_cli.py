"""Shared command-line orchestration for MPI correlation measurements."""

from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np

from .measurement_weights import attach_weight_metadata
from .tpcf_cache import plan_pair_cache, save_tpcf_result


def root_control(comm, prepare):
    """Broadcast root preparation, skip decisions, and errors."""
    rank = comm.Get_rank()
    state, control = None, None
    if rank == 0:
        try:
            state = prepare()
            control = {"error": None, "skip": state["skip"]}
            if "parts" in state:
                control["parts"] = state["parts"]
        except Exception as exc:
            control = {"error": f"MPI input preparation failed: {type(exc).__name__}: {exc}"}
    control = comm.bcast(control, root=0)
    if control["error"]:
        if rank == 0:
            print(control["error"], file=sys.stderr, flush=True)
        return state, control, 1
    if control["skip"]:
        if rank == 0:
            print(control["skip"], flush=True)
        return state, control, 0
    return state, control, None


def prepare_cache(args, expected_metadata=None):
    """Select reusable pair counts and outputs on the root rank."""
    state = {"data": None, "random": None, "counts": {}, "parts": [], "outputs": {}, "skip": None}
    print("[1/4] Checking cached results ...", flush=True)
    if expected_metadata is None:
        # Mock workflow retains its existing cache policy and formats.
        rr_path = Path(args.rr_filename)
        if args.only_run_rr and rr_path.exists() and not args.force_rr:
            state["skip"] = f"RR file {rr_path} exists, skipping"
            return state
        if not args.only_run_rr:
            tpcf_path = Path(args.tpcf_filename)
            if tpcf_path.exists() and not args.force:
                state["skip"] = f"tpCF result {tpcf_path} exists, skipping"
                return state
        if args.only_run_rr:
            state["parts"] = ["RR"]
            state["outputs"]["RR"] = rr_path
            if args.verbose:
                print(f"       RR: {'forced recomputation' if args.force_rr else 'cache missing'} "
                      f"-> {rr_path}", flush=True)
        else:
            for name, filename, force in (
                ("DD", args.dd_filename, args.force),
                ("DR", args.dr_filename, args.force),
                ("RR", rr_path, args.force_rr),
            ):
                if filename is not None and filename.exists() and not force:
                    print(f"Loading existing {name} from {filename}", flush=True)
                    started = perf_counter()
                    state["counts"][name] = joblib.load(filename)
                    if args.verbose:
                        print(f"       {name} cache loaded in {perf_counter() - started:.2f}s", flush=True)
                else:
                    state["parts"].append(name)
                    if name == "RR" or args.save_dd_dr:
                        state["outputs"][name] = filename
                    if args.verbose:
                        print(f"       {name}: {'forced recomputation' if force else 'cache missing'}; "
                              f"save={state['outputs'].get(name, 'disabled')}", flush=True)
        return state

    pair_paths = {
        "DD": args.dd_filename,
        "DR": args.dr_filename,
        "RR": Path(args.rr_filename),
    }
    plan = plan_pair_cache(
        pair_paths, expected_metadata,
        force=args.force, force_rr=args.force_rr,
        save_dd_dr=args.save_dd_dr, only_run_rr=args.only_run_rr,
        verbose=args.verbose,
    )
    state.update(plan)
    return state


def run_measurement(args, prepare_run, print_configuration, *, mock=False, ap=False,
                    analytic=False):
    if mock and analytic:
        raise ValueError("mock and analytic measurements are mutually exclusive")
    try:
        from mpi4py import MPI
    except ImportError:
        print("Error: MPI measurement requires mpi4py (install LSS_python[mpi])", file=sys.stderr)
        return 1

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    run_started = perf_counter()
    def prepare():
        if args.verbose:
            print_configuration(args, comm.Get_size())
        return prepare_run(args)

    state, control, status = root_control(comm, prepare)
    if status is not None:
        return status

    if control["parts"]:
        # Import collectively before entering the MPI counting function.
        import_error = None
        try:
            from LSS_python.tpcf_mpi import run_tpCF_mpi, run_tpCF_mock_mpi
            count_pairs = run_tpCF_mock_mpi if mock else run_tpCF_mpi
        except Exception as exc:
            import_error = f"rank {rank}: {type(exc).__name__}: {exc}"
        errors = [error for error in comm.allgather(import_error) if error]
        if errors:
            if rank == 0:
                print("MPI counting import failed: " + "; ".join(errors), file=sys.stderr, flush=True)
            return 1
        if rank == 0:
            print(f"[3/4] Computing {', '.join(control['parts'])} using {comm.Get_size()} MPI ranks "
                  f"and {args.nthreads} threads per rank", flush=True)
        try:
            extra = {}
            if not mock:
                extra["boxsize"] = state["boxsize"] if ap and rank == 0 else args.boxsize
                extra["periodic"] = bool(getattr(args, "periodic", False))
                extra["pair_metadata"] = state.get("metadata_context") if rank == 0 else None
            result = count_pairs(
                state["data"] if rank == 0 else None,
                state["random"] if rank == 0 else None,
                np.linspace(args.smin, args.smax, args.sbin + 1), args.mubin, args.with_weight,
                run_parts=control["parts"], refine_factors=args.xyz_refine_factors,
                output_dict=state["outputs"] if rank == 0 else None,
                nthreads=args.nthreads, verbose=args.verbose,
                ngrids=args.ngrids, mpicomm=comm,
                **extra,
            )
        except Exception as exc:
            if rank == 0:
                print(f"MPI counting failed: {exc}", file=sys.stderr, flush=True)
            return 1
        if rank == 0:
            state["counts"].update({name: result[name] for name in control["parts"]})
    elif rank == 0:
        print("[3/4] All pair counts already exist, using cached results", flush=True)

    error = None
    if rank == 0:
        try:
            if analytic:
                from LSS_python.tpcf import cal_tpCF_analytic_from_DD

                started = perf_counter()
                print("[4/4] Computing tpCF from DD and analytic RR...", flush=True)
                effective_box = state["boxsize"] if ap else args.boxsize
                result = cal_tpCF_analytic_from_DD(
                    state["counts"]["DD"], state["data"], args.sbin, args.mubin,
                    effective_box, args.with_weight,
                    dd_weighted=args.with_weight if "DD" in control["parts"] else None,
                )
                if args.verbose:
                    print(f"       tpCF calculation finished in {perf_counter() - started:.2f}s", flush=True)
                filename = Path(args.tpcf_filename)
                print(f"       Saving tpCF result to {filename} ...", flush=True)
                started = perf_counter()
                if not ap:
                    attach_weight_metadata(result, args)
                save_tpcf_result(filename, result, state.get("tpcf_metadata"))
                print(f"Saved tpCF result to {filename}", flush=True)
                if args.verbose:
                    print(f"       Save finished in {perf_counter() - started:.2f}s", flush=True)
            elif not args.only_run_rr:
                from LSS_python.tpcf import cal_tpCF_from_pairs

                started = perf_counter()
                print("[4/4] Computing tpCF from pair counts...", flush=True)
                counts = state["counts"]
                # Mock pair counting always passes the base-weight column to
                # Corrfunc, so the estimator must use weighted sums for it.
                count_weighted = True if mock else args.with_weight
                result = cal_tpCF_from_pairs(
                    counts["DD"], counts["DR"], counts["RR"], state["data"], state["random"],
                    args.sbin, args.mubin, count_weighted,
                    dd_weighted=count_weighted if "DD" in control["parts"] else None,
                    dr_weighted=count_weighted if "DR" in control["parts"] else None,
                    rr_weighted=count_weighted if "RR" in control["parts"] else None,
                )
                if args.verbose:
                    print(f"       tpCF calculation finished in {perf_counter() - started:.2f}s", flush=True)
                filename = Path(args.tpcf_filename)
                print(f"       Saving tpCF result to {filename} ...", flush=True)
                started = perf_counter()
                if not ap:
                    attach_weight_metadata(result, args)
                if mock:
                    filename.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(result, filename)
                else:
                    save_tpcf_result(filename, result, state.get("tpcf_metadata"))
                print(f"Saved tpCF result to {filename}", flush=True)
                if args.verbose:
                    print(f"       Save finished in {perf_counter() - started:.2f}s", flush=True)
            else:
                print(f"[4/4] RR-only result saved to {args.rr_filename}", flush=True)
            print(f"Done! Total elapsed: {perf_counter() - run_started:.2f}s", flush=True)
        except Exception as exc:
            error = f"MPI result processing failed: {type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error:
        if rank == 0:
            print(error, file=sys.stderr, flush=True)
        return 1
    return 0

