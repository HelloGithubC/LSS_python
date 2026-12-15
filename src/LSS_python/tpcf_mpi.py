"""MPI orchestration for full (periodic or non-periodic), Jackknife and subsample measurements.

All ranks call run_tpCF_mpi collectively. The designated root prepares spatial
blocks and tasks; ranks receive the blocks needed by their assigned tasks and
use pair_counting's serial cores. Catalog arrays travel in bounded MPI buffer
messages; only small metadata uses pickle. Raw histograms are reduced
with MPI SUM, then root returns Corrfunc-compatible structured arrays and writes
requested files. Resampling instead gathers region-labelled counts and reuses
cov's cache, normalization and reconstruction workflow on root. MPI is imported
lazily, keeping it an optional dependency.
"""

from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np

from .corrfunc import call_DDsmu_mocks, normalize_boxsize
from .pair_counting import (
    PAIR_TYPES,
    PairCounts,
    build_pair_tasks,
    count_pair_task,
    prepare_catalogs,
    split_catalog_into_blocks,
    sum_pair_counts,
)
from .tpcf_cache import attach_pair_metadata, build_pair_metadata, save_pair_counts


__all__ = [
    "run_tpCF_mpi",
    "run_tpCF_mock_mpi",
    "run_jackknife_tpCF_mpi",
    "run_subsample_tpCF_mpi",
]

_TRANSFER_CHUNK_BYTES = 256 * 1024**2


def _array_layout(array):
    """Describe a contiguous numeric buffer, preserving structured dtype metadata."""
    if not array.flags.c_contiguous or array.dtype.hasobject:
        raise ValueError("MPI array transfers require C-contiguous, non-object arrays")
    if array.dtype.names:
        dtype_metadata = None
        if array.dtype.metadata is not None:
            dtype_metadata = dict(array.dtype.metadata)
        return array.shape, array.dtype.descr, dtype_metadata
    return array.shape, array.dtype.str, None


def _layout_dtype(layout):
    """Reconstruct a dtype from (shape, description, metadata)."""
    _, dtype_description, dtype_metadata = layout
    dtype = np.dtype(dtype_description)
    if dtype_metadata is not None:
        dtype = np.dtype(dtype, metadata=dtype_metadata)
    return dtype


def _buffer_chunks(array):
    """Yield byte views with bounded MPI counts, without copying the array."""
    buffer = array.reshape(-1).view(np.uint8)
    for start in range(0, buffer.size, _TRANSFER_CHUNK_BYTES):
        yield buffer[start:start + _TRANSFER_CHUNK_BYTES]


def _check_receive_allocation(comm, error, stage):
    """Make allocation failures collective before sending any array buffers."""
    errors = comm.allgather(error)
    failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors)
                if message is not None]
    if failures:
        raise RuntimeError(f"MPI {stage} failed: " + "; ".join(failures))


def _abort_transfer(comm, exc):
    """Terminate peers when an in-progress buffer transfer cannot complete."""
    try:
        print(f"[MPI rank {comm.Get_rank()}] Buffer transfer failed: {_failure(exc)}",
              file=sys.stderr, flush=True)
    finally:
        comm.Abort(1)


def _distribute_work(comm, packages, root):
    """Scatter small task/layout metadata, then send catalog buffers in chunks."""
    from mpi4py import MPI

    rank = comm.Get_rank()
    metadata, error = None, None
    if rank == root:
        try:
            metadata = [
                (tasks, *({key: _array_layout(block) for key, block in blocks.items()}
                          for blocks in (data, random)))
                for tasks, data, random in packages
            ]
        except Exception as exc:
            error = _failure(exc)
    error = comm.bcast(error, root=root)
    if error is not None:
        raise RuntimeError(f"MPI catalog metadata failed on rank {root}: {error}")
    tasks, data_layouts, random_layouts = comm.scatter(metadata, root=root)

    local, error = None, None
    try:
        if rank == root:
            local = packages[root]
        else:
            data, random = (
                {key: np.empty(layout[0], dtype=_layout_dtype(layout))
                 for key, layout in layouts.items()}
                for layouts in (data_layouts, random_layouts)
            )
            local = tasks, data, random
    except Exception as exc:
        error = _failure(exc)
    _check_receive_allocation(comm, error, "catalog receive allocation")

    try:
        if rank == root:
            for destination, (_, data, random) in enumerate(packages):
                if destination == root:
                    continue
                for blocks in (data, random):
                    for block in blocks.values():
                        for chunk in _buffer_chunks(block):
                            comm.Send([chunk, MPI.BYTE], dest=destination, tag=0)
        else:
            for blocks in local[1:]:
                for block in blocks.values():
                    for chunk in _buffer_chunks(block):
                        comm.Recv([chunk, MPI.BYTE], source=root, tag=0)
    except BaseException as exc:
        _abort_transfer(comm, exc)
        raise
    return local


def _broadcast_result(comm, result, root):
    """Broadcast result layouts and bounded buffers, including structured dtypes."""
    from mpi4py import MPI

    rank = comm.Get_rank()
    metadata, error = None, None
    if rank == root:
        try:
            metadata = {name: None if result[name] is None else _array_layout(result[name])
                        for name in PAIR_TYPES}
        except Exception as exc:
            error = _failure(exc)
    metadata, error = comm.bcast((metadata, error), root=root)
    if error is not None:
        raise RuntimeError(f"MPI result metadata failed on rank {root}: {error}")

    error = None
    if rank != root:
        try:
            result = {name: None if layout is None else
                      np.empty(layout[0], dtype=_layout_dtype(layout))
                      for name, layout in metadata.items()}
        except Exception as exc:
            error = _failure(exc)
    _check_receive_allocation(comm, error, "result receive allocation")
    try:
        for name in PAIR_TYPES:
            if result[name] is not None:
                for chunk in _buffer_chunks(result[name]):
                    comm.Bcast([chunk, MPI.BYTE], root=root)
    except BaseException as exc:
        _abort_transfer(comm, exc)
        raise
    return result


def _log(message, verbose, rank):
    if verbose:
        print(f"[MPI rank {rank}] {message}", flush=True)


def _positive_integer(value, name):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or value < 1):
        raise ValueError(f"{name} must be a positive integer")


def _run_parts(run_parts):
    parts = [run_parts] if isinstance(run_parts, str) else list(run_parts)
    if any(not isinstance(part, str) for part in parts):
        raise ValueError("run_parts must contain DD, DR, RR, or all")
    parts = {part.upper() for part in parts}
    if parts - set(PAIR_TYPES) - {"ALL"}:
        raise ValueError("run_parts must contain DD, DR, RR, or all")
    return tuple(name for name in PAIR_TYPES if "ALL" in parts or name in parts)


def _assign_tasks(tasks, data_blocks, random_blocks, size):
    """Balance first-block task groups while reusing their input blocks.

    Costs approximate candidate pair products, rather than measured Corrfunc
    runtime. Each task is assigned exactly once; root participates like any rank.
    """
    groups = {}
    for task in tasks:
        first_blocks = random_blocks if task.pair_type == "RR" else data_blocks
        second_blocks = data_blocks if task.pair_type == "DD" else random_blocks
        nfirst, nsecond = len(first_blocks[task.first]), len(second_blocks[task.second])
        cost = nfirst * (nfirst - 1) // 2 if task.autocorr else nfirst * nsecond
        group = groups.setdefault(task.first, [0, []])
        group[0] += max(1, cost)
        group[1].append(task)

    assigned = [[] for _ in range(size)]
    loads = [0] * size
    for first, (cost, group_tasks) in sorted(groups.items(), key=lambda item: (-item[1][0], item[0])):
        rank = min(range(size), key=lambda r: (loads[r], len(assigned[r]), r))
        assigned[rank].extend(group_tasks)
        loads[rank] += cost

    packages = []
    for rank_tasks in assigned:
        data_ids, random_ids = set(), set()
        for task in rank_tasks:
            if task.pair_type == "DD":
                data_ids.update((task.first, task.second))
            elif task.pair_type == "DR":
                data_ids.add(task.first)
                random_ids.add(task.second)
            else:
                random_ids.update((task.first, task.second))
        packages.append((
            tuple(rank_tasks),
            {i: data_blocks[i] for i in sorted(data_ids)},
            {i: random_blocks[i] for i in sorted(random_ids)},
        ))
    return packages


def _count_local_tasks(tasks, data_blocks, random_blocks, config, rank, *, task_counter=None):
    """Yield unmodified task results with progress at task boundaries."""
    total = len(tasks)
    started = last_report = perf_counter()
    report_every = max(1, (total + 19) // 20)
    verbose = config["verbose"]
    _log(f"Counting {total:,} assigned tasks ...", verbose, rank)
    for completed, task in enumerate(tasks, 1):
        task_started = perf_counter()
        report = completed == 1 or (completed - 1) % report_every == 0
        if verbose and report:
            first_blocks = random_blocks if task.pair_type == "RR" else data_blocks
            second_blocks = data_blocks if task.pair_type == "DD" else random_blocks
            mode = "auto" if task.autocorr else "cross"
            _log(f"Starting task {completed:,}/{total:,}: {task.pair_type} {mode}, "
                 f"blocks=({task.first}, {task.second}), "
                 f"points=({len(first_blocks[task.first]):,}, {len(second_blocks[task.second]):,})",
                 verbose, rank)
        if task_counter is None:
            result = count_pair_task(
                task, data_blocks, random_blocks, config["sedges"], config["mubin"],
                config["with_weight"], config["boxsize"], nthreads=config["nthreads"],
                refine_factors=config["refine_factors"],
                periodic=config.get("periodic", False),
                prepared=config.get("prepared", False),
            )
        else:
            result = task_counter(task, data_blocks, random_blocks, config)
        now = perf_counter()
        if verbose and (report or completed == total or now - last_report >= 30.0):
            _log(f"Task progress {completed:,}/{total:,} ({100.0 * completed / total:.1f}%): "
                 f"{task.pair_type} blocks=({task.first}, {task.second}), "
                 f"task={now - task_started:.2f}s, elapsed={now - started:.2f}s",
                 verbose, rank)
            last_report = now
        yield result
    _log(f"All {total:,} local tasks counted.", verbose, rank)


def _validate_common_inputs(sedges, mubin, with_weight, run_parts,
                            refine_factors, nthreads, ngrids, *, positive_smin=False):
    """Validate binning, thread, refinement, and grid parameters."""
    parts = _run_parts(run_parts)
    _positive_integer(mubin, "mubin")
    _positive_integer(nthreads, "nthreads")
    if not isinstance(with_weight, (bool, np.bool_)):
        raise ValueError("with_weight must be boolean")
    if len(refine_factors) != 3:
        raise ValueError("refine_factors must contain three positive integers")
    for factor in refine_factors:
        _positive_integer(factor, "refine_factors")
    edges = np.asarray(sedges, dtype=np.float64)
    invalid_start = edges[0] <= 0 if positive_smin else edges[0] < 0
    if (edges.ndim != 1 or len(edges) < 2 or np.any(~np.isfinite(edges))
            or invalid_start or np.any(np.diff(edges) <= 0)):
        bound = "strictly positive" if positive_smin else "non-negative"
        raise ValueError(f"sedges must be finite, {bound}, and strictly increasing")
    grid = np.asarray(ngrids)
    if grid.ndim == 0:
        grid = np.repeat(grid, 3)
    if (grid.shape != (3,) or not np.issubdtype(grid.dtype, np.integer)
            or np.any(grid <= 0)):
        raise ValueError("ngrids must contain one or three positive integers")
    return parts, edges, grid


def _build_block_packages(data_blocks, random_blocks, grid, parts, size, verbose, root,
                          *, periodic=False):
    """Build internal/adjacent block tasks and assign balanced per-rank packages."""
    _log("Building internal and neighboring block-pair tasks ...", verbose, root)
    tasks = tuple(task for task in build_pair_tasks(
        data_blocks, random_blocks, grid, periodic=periodic)
        if task.pair_type in parts)
    if verbose:
        for name in parts:
            selected = [task for task in tasks if task.pair_type == name]
            internal = sum(task.first == task.second for task in selected)
            _log(f"{name} tasks: internal={internal:,}, cross-block={len(selected) - internal:,}, "
                 f"total={len(selected):,}", verbose, root)
    _log(f"Assigning {len(tasks):,} tasks to {size} ranks ...", verbose, root)
    packages = _assign_tasks(tasks, data_blocks, random_blocks, size)
    if verbose:
        for rank, (rank_tasks, rank_data, rank_random) in enumerate(packages):
            breakdown = ", ".join(f"{name}={sum(task.pair_type == name for task in rank_tasks):,}"
                                  for name in parts)
            payload = sum(block.nbytes for blocks in (rank_data, rank_random) for block in blocks.values())
            _log(f"Assignment for rank {rank}: tasks={len(rank_tasks):,} ({breakdown}), "
                 f"data/random blocks={len(rank_data):,}/{len(rank_random):,}, "
                 f"catalog payload={payload / 1024**3:.3f} GiB", verbose, root)
    return packages


def _prepare_work(data, random, sedges, mubin, with_weight, run_parts,
                  refine_factors, output_dict, nthreads, verbose, boxsize,
                  ngrids, size, broadcast_result, root=0, periodic=False,
                  pair_metadata=None):
    """Validate root inputs and prepare metadata plus per-rank block packages."""
    if not isinstance(periodic, (bool, np.bool_)):
        raise ValueError("periodic must be boolean")
    periodic = bool(periodic)
    parts, edges, grid = _validate_common_inputs(
        sedges, mubin, with_weight, run_parts, refine_factors, nthreads, ngrids,
    )
    min_blocks = 3 if periodic else 2
    if np.any(grid < min_blocks):
        raise ValueError(
            f"{'periodic' if periodic else 'non-periodic'} MPI box counting "
            f"requires at least {min_blocks} blocks along each axis"
        )
    box = normalize_boxsize(boxsize, required=True)
    if edges[-1] > np.min(box / grid):
        raise ValueError("smax must not exceed the smallest block width")
    if periodic and edges[-1] >= 0.5 * np.min(box):
        raise ValueError("periodic pair counting requires smax < min(boxsize) / 2")

    need_data = "DD" in parts or "DR" in parts
    need_random = "RR" in parts or "DR" in parts
    if need_data and data is None:
        raise ValueError("requested DD/DR requires data_catalog on root")
    if need_random and random is None:
        raise ValueError("requested DR/RR requires random_catalog on root")
    _log("Validating catalog inputs and preparing columns/precision ...", verbose, root)
    if need_data and need_random:
        data, random = prepare_catalogs(
            data, random, with_weight=with_weight, periodic=periodic, boxsize=box,
        )
    elif need_data:
        data, _ = prepare_catalogs(
            data, with_weight=with_weight, periodic=periodic, boxsize=box,
        )
    elif need_random:
        random, _ = prepare_catalogs(
            random, with_weight=with_weight, periodic=periodic, boxsize=box,
        )
    empty = np.empty((0, 4 if with_weight else 3), dtype=np.float64)
    nblocks = int(np.prod(grid))
    _log(f"Partition: grid={grid.tolist()}, blocks={nblocks:,}, "
         f"block widths={(box / grid).tolist()}, smax={edges[-1]:g}", verbose, root)
    catalogs = []
    for label, catalog, needed in (("data", data, need_data), ("random", random, need_random)):
        if not needed:
            catalogs.append((empty,) * nblocks)
            continue
        _log(f"Splitting {label}: {len(catalog):,} points, dtype={catalog.dtype} ...", verbose, root)
        started = perf_counter()
        blocks = split_catalog_into_blocks(
            catalog, box, grid, with_weight, periodic=periodic, prepared=True,
        )
        catalogs.append(blocks)
        if verbose:
            populations = np.array([len(block) for block in blocks])
            _log(f"{label} split complete in {perf_counter() - started:.2f}s: "
                 f"nonempty blocks={np.count_nonzero(populations):,}/{nblocks:,}, "
                 f"points per block min/mean/max="
                 f"{populations.min():,}/{populations.mean():.1f}/{populations.max():,}", verbose, root)
    data_blocks, random_blocks = catalogs
    packages = _build_block_packages(
        data_blocks, random_blocks, grid, parts, size, verbose, root,
        periodic=periodic,
    )
    outputs = {name: None if output_dict is None else output_dict.get(name) for name in parts}
    config = {
        "sedges": edges, "mubin": int(mubin), "with_weight": bool(with_weight),
        "parts": parts, "boxsize": box, "periodic": periodic,
        "prepared": True,
        "refine_factors": tuple(refine_factors),
        "nthreads": int(nthreads), "verbose": bool(verbose), "outputs": outputs,
        "broadcast_result": bool(broadcast_result),
        "attach_metadata": True,
        "metadata_context": {} if pair_metadata is None else dict(pair_metadata),
    }
    return config, packages


def _prepare_mock_catalogs(mock_catalog, random_catalog, need_data, need_random, with_weight):
    """Validate (RA, DEC, R, weight, ...) catalogs and align float32/float64 precision."""
    if need_data and mock_catalog is None:
        raise ValueError("requested DD/DR requires mock_catalog on root")
    if need_random and random_catalog is None:
        raise ValueError("requested DR/RR requires random_catalog on root")

    sources = {}
    for label, catalog, needed in (("mock", mock_catalog, need_data), ("random", random_catalog, need_random)):
        if not needed:
            continue
        arr = np.asarray(catalog)
        if arr.dtype.names is not None:
            raise ValueError(f"{label}_catalog must be a plain numeric array, not a structured array")
        if arr.ndim != 2 or arr.shape[1] < 4:
            raise ValueError(f"{label}_catalog must have shape (N, >=4)")
        if np.iscomplexobj(arr) or arr.dtype.hasobject:
            raise ValueError(f"{label}_catalog coordinates and weights must be real-valued")
        sources[label] = arr

    dtype = np.result_type(*(arr.dtype for arr in sources.values()))
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        dtype = np.dtype("float64")

    prepared = {"mock": None, "random": None}
    for label, arr in sources.items():
        coords = np.array(arr[:, :3], dtype=dtype, copy=True)
        if with_weight and arr.shape[1] > 4:
            weights = np.prod(np.asarray(arr[:, 3:], dtype=dtype), axis=1, dtype=dtype)
        else:
            weights = np.asarray(arr[:, 3], dtype=dtype)
        if not np.isfinite(coords).all() or not np.isfinite(weights).all():
            raise ValueError(f"{label}_catalog coordinates and weights must be finite")
        # Wrap RA to [0, 360] on root before partitioning so Corrfunc's per-call
        # fix_ra_dec cannot shift individual blocks inconsistently.
        if len(coords) > 0 and (np.any(coords[:, 0] < 0.0) or np.any(coords[:, 0] > 360.0)):
            coords[:, 0] = np.mod(coords[:, 0], dtype.type(360.0))
        prepared[label] = np.ascontiguousarray(np.column_stack((coords, weights)))
    return prepared["mock"], prepared["random"]


def _spherical_to_cartesian(catalog):
    """Convert (RA[deg], DEC[deg], R) to float64 Cartesian positions for partitioning."""
    if len(catalog) == 0:
        return np.empty((0, 3), dtype=np.float64)
    ra = np.deg2rad(catalog[:, 0].astype(np.float64))
    dec = np.deg2rad(catalog[:, 1].astype(np.float64))
    r = catalog[:, 2].astype(np.float64)
    cos_dec = np.cos(dec)
    return np.column_stack((r * cos_dec * np.cos(ra), r * cos_dec * np.sin(ra), r * np.sin(dec)))


def _mock_grid_geometry(xyz_catalogs, grid, smax):
    """Compute joint Cartesian bounding box and cell widths, checking smax invariant."""
    nonempty = [xyz for xyz in xyz_catalogs if len(xyz) > 0]
    if not nonempty:
        return np.zeros(3, dtype=np.float64), np.ones(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    mins = np.min([xyz.min(axis=0) for xyz in nonempty], axis=0)
    maxs = np.max([xyz.max(axis=0) for xyz in nonempty], axis=0)
    spans = maxs - mins
    for axis in range(3):
        if grid[axis] > 1 and spans[axis] / grid[axis] < smax:
            raise ValueError("smax must not exceed the smallest block width")
    widths = np.where(spans > 0, spans / grid, 1.0)
    return mins, widths, spans


def _split_mock_into_blocks(catalog, xyz, mins, widths, grid):
    """Partition original (RA, DEC, R, weight) rows using temporary Cartesian cells."""
    shape = tuple(int(n) for n in grid)
    nblocks = int(np.prod(grid))
    if len(catalog) == 0:
        empty = np.empty((0, 4), dtype=catalog.dtype)
        return (empty,) * nblocks
    cells = np.floor((xyz - mins) / widths).astype(np.int64)
    cells = np.clip(cells, 0, grid - 1)
    labels = np.ravel_multi_index(cells.T, shape)
    order = np.argsort(labels, kind="stable")
    ordered = np.ascontiguousarray(catalog[order])
    offsets = np.concatenate(([0], np.cumsum(np.bincount(labels, minlength=nblocks))))
    return tuple(ordered[start:stop] for start, stop in zip(offsets[:-1], offsets[1:]))


def _is_degenerate_mock_task(data1, data2, autocorr):
    """Return True when a task has zero positive-separation pairs due to emptiness or coincidence."""
    if len(data1) == 0 or (autocorr and len(data1) < 2) or (not autocorr and len(data2) == 0):
        return True
    first = data1[0, :3]
    if len(data1) > 1 and np.array_equal(data1[1, :3], first) and np.all(data1[:, :3] == first):
        if autocorr:
            return True
        if np.array_equal(data2[0, :3], first) and np.all(data2[:, :3] == first):
            return True
    elif len(data1) == 1 and not autocorr:
        if np.array_equal(data2[0, :3], first) and np.all(data2[:, :3] == first):
            return True
    if data1[0, 2] == 0.0 and np.all(data1[:, 2] == 0.0):
        return autocorr or np.all(data2[:, 2] == 0.0)
    return False


def _count_mock_pair_task(task, data_blocks, random_blocks, config):
    """Count one mock block or adjacent block pair using Corrfunc.mocks.DDsmu_mocks."""
    first_blocks = random_blocks if task.pair_type == "RR" else data_blocks
    second_blocks = data_blocks if task.pair_type == "DD" else random_blocks
    data1 = first_blocks[task.first]
    data2 = None if task.autocorr else second_blocks[task.second]
    edges = config["sedges"]
    mubin = config["mubin"]
    muedges = np.linspace(0.0, 1.0, mubin + 1)
    shape = (len(edges) - 1, mubin)
    if _is_degenerate_mock_task(data1, data2, task.autocorr):
        return task, PairCounts(
            np.zeros(shape, dtype=np.uint64), np.zeros(shape, dtype=np.float64),
            edges, muedges, config["with_weight"],
        )
    raw = call_DDsmu_mocks(
        data1, data2, edges, mubin,
        refine_factors=config["refine_factors"], nthreads=config["nthreads"],
        autocorr=task.autocorr, cosmology=config["cosmology"],
    )
    npairs = raw["npairs"].reshape(shape)
    wpairs = npairs.astype(np.float64) * raw["weightavg"].reshape(shape)
    return task, PairCounts(npairs, wpairs, edges, muedges, config["with_weight"])


def _prepare_mock_work(mock_catalog, random_catalog, sedges, mubin, with_weight,
                       run_parts, refine_factors, output_dict, nthreads,
                       verbose, ngrids, cosmology, size, broadcast_result, root=0):
    """Validate root mock inputs and prepare temporary 3D Cartesian block packages."""
    parts, edges, grid = _validate_common_inputs(
        sedges, mubin, with_weight, run_parts, refine_factors, nthreads, ngrids,
        positive_smin=True,
    )
    _positive_integer(cosmology, "cosmology")
    need_data = "DD" in parts or "DR" in parts
    need_random = "RR" in parts or "DR" in parts
    _log("Validating mock catalog inputs and preparing columns/precision ...", verbose, root)
    mock_catalog, random_catalog = _prepare_mock_catalogs(
        mock_catalog, random_catalog, need_data, need_random, with_weight,
    )
    mock_xyz = _spherical_to_cartesian(mock_catalog) if need_data else None
    random_xyz = _spherical_to_cartesian(random_catalog) if need_random else None
    mins, widths, spans = _mock_grid_geometry(
        [xyz for xyz in (mock_xyz, random_xyz) if xyz is not None],
        grid, edges[-1],
    )
    nblocks = int(np.prod(grid))
    _log(f"Mock Cartesian partition: grid={grid.tolist()}, blocks={nblocks:,}, "
         f"mins={mins.tolist()}, spans={spans.tolist()}, "
         f"block widths={widths.tolist()}, smax={edges[-1]:g}", verbose, root)

    empty = np.empty((0, 4), dtype=np.float64)
    blocks_by_role = []
    for label, catalog, xyz, needed in (
        ("mock", mock_catalog, mock_xyz, need_data),
        ("random", random_catalog, random_xyz, need_random),
    ):
        if not needed:
            blocks_by_role.append((empty,) * nblocks)
            continue
        _log(f"Splitting {label}: {len(catalog):,} points, dtype={catalog.dtype} ...", verbose, root)
        started = perf_counter()
        blocks = _split_mock_into_blocks(catalog, xyz, mins, widths, grid)
        blocks_by_role.append(blocks)
        if verbose:
            populations = np.array([len(block) for block in blocks])
            _log(f"{label} split complete in {perf_counter() - started:.2f}s: "
                 f"nonempty blocks={np.count_nonzero(populations):,}/{nblocks:,}, "
                 f"points per block min/mean/max="
                 f"{populations.min():,}/{populations.mean():.1f}/{populations.max():,}", verbose, root)
    data_blocks, random_blocks = blocks_by_role
    packages = _build_block_packages(data_blocks, random_blocks, grid, parts, size, verbose, root)
    outputs = {name: None if output_dict is None else output_dict.get(name) for name in parts}
    config = {
        "sedges": edges, "mubin": int(mubin), "with_weight": bool(with_weight),
        "parts": parts, "refine_factors": tuple(refine_factors),
        "nthreads": int(nthreads), "cosmology": int(cosmology),
        "verbose": bool(verbose), "outputs": outputs,
        "broadcast_result": bool(broadcast_result),
    }
    return config, packages


def _corrfunc_result(counts, *, mu_field="mu_max", populate_weightavg=None):
    """Restore a Corrfunc DDsmu/DDsmu_mocks structured output from a global raw histogram."""
    result = np.zeros(counts.npairs.size, dtype=[
        ("smin", np.float64), ("smax", np.float64), ("savg", np.float64),
        (mu_field, np.float64), ("npairs", np.uint64), ("weightavg", np.float64),
    ])
    mubin = counts.npairs.shape[1]
    result["smin"] = np.repeat(counts.sedges[:-1], mubin)
    result["smax"] = np.repeat(counts.sedges[1:], mubin)
    result[mu_field] = np.tile(np.arange(1, mubin + 1) * (1.0 / mubin), len(counts.sedges) - 1)
    result["npairs"] = counts.npairs.ravel()
    use_weights = counts.with_weight if populate_weightavg is None else populate_weightavg
    if use_weights:
        np.divide(counts.wpairs.ravel(), result["npairs"], out=result["weightavg"],
                  where=result["npairs"] != 0)
    return result


def _failure(exc):
    return f"{type(exc).__name__}: {exc}"


def _execute_tpCF_mpi(caller_name, prepare_fn, task_counter, *, mu_field="mu_max",
                      populate_weightavg=None, verbose=False, mpicomm=None, root=0):
    """Shared collective MPI block-task execution, reduction, saving, and optional broadcast."""
    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise ImportError(f"{caller_name} requires the optional mpi4py dependency") from exc
    comm = MPI.COMM_WORLD if mpicomm is None else mpicomm
    rank, size = comm.Get_rank(), comm.Get_size()
    if (not isinstance(root, (int, np.integer)) or isinstance(root, (bool, np.bool_))
            or not 0 <= root < size):
        raise ValueError("root must be a valid rank in mpicomm")

    config, packages, error = None, None, None
    if rank == root:
        try:
            prepare_started = perf_counter()
            _log("Preparing MPI block counting ...", verbose, root)
            config, packages = prepare_fn(size)
            if config["verbose"]:
                _log(f"Preparation finished in {perf_counter() - prepare_started:.2f}s; "
                     f"tasks per rank={[len(package[0]) for package in packages]}; "
                     f"OpenMP threads per rank={config['nthreads']}", True, root)
        except Exception as exc:
            error = _failure(exc)
    config, error = comm.bcast((config, error), root=root)
    if error is not None:
        raise RuntimeError(f"MPI preparation failed on rank {root}: {error}")

    if rank == root:
        _log("Distributing task metadata and catalog buffers "
             f"(messages <= {_TRANSFER_CHUNK_BYTES / 1024**2:g} MiB) ...",
             config["verbose"], root)
    distributed_at = perf_counter()
    tasks, data_blocks, random_blocks = _distribute_work(comm, packages, root)
    del packages
    _log(f"Received {len(tasks):,} tasks on {MPI.Get_processor_name()}, "
         f"data/random blocks={len(data_blocks):,}/{len(random_blocks):,}; "
         f"distribution elapsed={perf_counter() - distributed_at:.2f}s", config["verbose"], rank)
    local, error = None, None
    try:
        local_started = perf_counter()
        local = sum_pair_counts(
            _count_local_tasks(tasks, data_blocks, random_blocks, config, rank,
                               task_counter=task_counter),
            config["sedges"], config["mubin"], config["with_weight"],
        )
        _log(f"Local counting and merge finished in {perf_counter() - local_started:.2f}s; "
             "waiting for other ranks ...", config["verbose"], rank)
    except Exception as exc:
        error = _failure(exc)
    errors = comm.allgather(error)
    failures = [f"rank {i}: {message}" for i, message in enumerate(errors) if message is not None]
    if failures:
        raise RuntimeError("MPI pair counting failed: " + "; ".join(failures))

    local_npairs = np.stack([local[name].npairs for name in PAIR_TYPES])
    local_wpairs = np.stack([local[name].wpairs for name in PAIR_TYPES])
    global_npairs = np.empty_like(local_npairs) if rank == root else None
    global_wpairs = np.empty_like(local_wpairs) if rank == root else None
    reduce_started = perf_counter()
    if rank == root:
        _log("All ranks finished; reducing raw integer counts and weighted sums ...", config["verbose"], root)
    comm.Reduce(local_npairs, global_npairs, op=MPI.SUM, root=root)
    comm.Reduce(local_wpairs, global_wpairs, op=MPI.SUM, root=root)

    result, error = None, None
    if rank == root:
        try:
            _log(f"MPI reduction finished in {perf_counter() - reduce_started:.2f}s; "
                 "restoring Corrfunc output arrays ...", config["verbose"], root)
            result = dict.fromkeys(PAIR_TYPES)
            muedges = np.linspace(0.0, 1.0, config["mubin"] + 1)
            for i, name in enumerate(PAIR_TYPES):
                if name not in config["parts"]:
                    continue
                counts = PairCounts(global_npairs[i], global_wpairs[i], config["sedges"],
                                    muedges, config["with_weight"])
                result[name] = _corrfunc_result(
                    counts, mu_field=mu_field, populate_weightavg=populate_weightavg,
                )
                if config.get("attach_metadata"):
                    context = config.get("metadata_context") or {}
                    metadata = build_pair_metadata(
                        name, periodic=config["periodic"], boxsize=config["boxsize"],
                        sedges=config["sedges"], mubin=config["mubin"],
                        with_weight=config["with_weight"], ap=context.get("ap"),
                        inputs=context.get("inputs"),
                        data_weights=context.get("data_weights"),
                        random_weights=context.get("random_weights"),
                    )
                    result[name] = attach_pair_metadata(result[name], metadata)
                filename = config["outputs"][name]
                if filename is not None:
                    save_started = perf_counter()
                    _log(f"Saving {name} to {filename} ...", config["verbose"], root)
                    if config.get("attach_metadata"):
                        save_pair_counts(filename, result[name])
                    else:
                        Path(filename).parent.mkdir(parents=True, exist_ok=True)
                        joblib.dump(result[name], filename)
                    _log(f"Saved {name} in {perf_counter() - save_started:.2f}s", config["verbose"], root)
            _log("MPI pair counting complete.", config["verbose"], root)
        except Exception as exc:
            error = _failure(exc)
    error = comm.bcast(error, root=root)
    if error is not None:
        raise RuntimeError(f"MPI output failed on rank {root}: {error}")
    if config["broadcast_result"]:
        return _broadcast_result(comm, result, root)
    return result


def run_tpCF_mpi(data_catalog, random_catalog, sedges, mubin, with_weight,
                 run_parts=("all",), refine_factors=(2, 2, 1), output_dict=None,
                 nthreads=1, verbose=False, *, boxsize, ngrids,
                 mpicomm=None, root=0, broadcast_result=False,
                 periodic=False, pair_metadata=None):
    """Collectively compute run_tpCF-compatible DD/DR/RR using MPI block tasks.

    All ranks must call this function with the same communicator and root. Other
    configuration and catalogs are taken only from root; non-root catalogs may
    be None. boxsize and ngrids describe the [0, boxsize] partition, with
    smax <= min(boxsize / ngrids). Non-periodic mode requires at least two blocks
    per axis; periodic mode requires at least three blocks per axis, wraps a
    working copy of catalog coordinates into [0, boxsize), and counts periodic
    DD/DR/RR pairs. ``pair_metadata`` may supply input identities, effective
    weight configurations, and AP geometry for saved/returned metadata.
    nthreads is the OpenMP count per rank.

    Requested entries are default Corrfunc structured arrays; unused entries are
    None. Only root returns the dictionary, unless broadcast_result=True. Other
    ranks otherwise return None. Only root writes output_dict files. Root input,
    Python worker, and output exceptions are propagated to every rank before the
    next collective phase. Fatal native/MPI failures remain MPI runtime errors.

    Raw pair weights are reduced before constructing weightavg. There is no
    normalization, local all-zero fallback, or special statistical correction;
    existing consumers retain their complete-result weight compatibility rule.
    Verbose logs describe preparation, distribution, per-rank task progress,
    reduction, and output. Progress is reported at completed task boundaries.
    Catalogs and optional result broadcasts use direct buffer messages of at
    most 256 MiB; task/layout metadata is sent separately using pickle.
    """
    return _execute_tpCF_mpi(
        "run_tpCF_mpi",
        lambda size: _prepare_work(
            data_catalog, random_catalog, sedges, mubin, with_weight, run_parts,
            refine_factors, output_dict, nthreads, verbose, boxsize, ngrids,
            size, broadcast_result, root=root, periodic=periodic,
            pair_metadata=pair_metadata,
        ),
        None,
        mu_field="mu_max",
        populate_weightavg=None,
        verbose=verbose,
        mpicomm=mpicomm,
        root=root,
    )


def run_tpCF_mock_mpi(mock_catalog, random_catalog, sedges, mubin, with_weight,
                      run_parts=("all",), refine_factors=(2, 2, 1), output_dict=None,
                      nthreads=1, verbose=False, *, ngrids, cosmology=1,
                      mpicomm=None, root=0, broadcast_result=False):
    """Collectively compute run_tpCF_mock-compatible DD/DR/RR using MPI block tasks.

    All ranks must call this function with the same communicator and root. Other
    configuration and catalogs (plain (N, >=4) arrays of RA[deg], DEC[deg],
    R[Mpc/h], base_weight, ...) are taken only from root; non-root catalogs may
    be None. Root temporarily maps (RA, DEC, R) into 3D Cartesian coordinates to
    partition the joint bounding box by ngrids (requiring smax <= min(block_width)
    on axes with ngrids > 1) and prunes pairs outside adjacent blocks, while
    keeping original (RA, DEC, R, weight) rows in blocks and calling
    Corrfunc.mocks.DDsmu_mocks (is_comoving_dist=True) per task.

    Matches run_tpCF_mock behavior: base weights in column 3 are always passed
    to DDsmu_mocks (and weightavg is populated) even when with_weight=False,
    and returned structured arrays use the 'mumax' field name.
    """
    return _execute_tpCF_mpi(
        "run_tpCF_mock_mpi",
        lambda size: _prepare_mock_work(
            mock_catalog, random_catalog, sedges, mubin, with_weight, run_parts,
            refine_factors, output_dict, nthreads, verbose, ngrids, cosmology,
            size, broadcast_result, root=root,
        ),
        _count_mock_pair_task,
        mu_field="mumax",
        populate_weightavg=True,
        verbose=verbose,
        mpicomm=mpicomm,
        root=root,
    )


def _gather_array_maps(comm, local, root):
    """Gather labelled result arrays through bounded buffers, retaining None."""
    from mpi4py import MPI

    rank = comm.Get_rank()
    layouts, error = None, None
    try:
        layouts = {key: None if value is None else _array_layout(value)
                   for key, value in local.items()}
    except Exception as exc:
        error = _failure(exc)
    _check_receive_allocation(comm, error, "result layout preparation")
    metadata = comm.gather(layouts, root=root)
    received, error = None, None
    if rank == root:
        try:
            received, seen = [], set()
            for source, mapping in enumerate(metadata):
                if seen.intersection(mapping):
                    raise ValueError("Duplicate resampling task results")
                seen.update(mapping)
                received.append(local if source == root else {
                    key: None if layout is None else np.empty(layout[0], dtype=_layout_dtype(layout))
                    for key, layout in mapping.items()
                })
        except Exception as exc:
            error = _failure(exc)
    _check_receive_allocation(comm, error, "resampling result receive allocation")
    try:
        if rank == root:
            for source, mapping in enumerate(received):
                if source == root:
                    continue
                for value in mapping.values():
                    if value is not None:
                        for chunk in _buffer_chunks(value):
                            comm.Recv([chunk, MPI.BYTE], source=source, tag=1)
        else:
            for value in local.values():
                if value is not None:
                    for chunk in _buffer_chunks(value):
                        comm.Send([chunk, MPI.BYTE], dest=root, tag=1)
    except BaseException as exc:
        _abort_transfer(comm, exc)
        raise
    if rank == root:
        return {key: value for mapping in received for key, value in mapping.items()}
    return None


def _execute_resampling_work(comm, packages, config, root):
    """Execute one collective counting phase, without statistical processing."""
    tasks, data_blocks, random_blocks = _distribute_work(comm, packages, root)
    rank = comm.Get_rank()
    local, error = {}, None
    try:
        if config["method"] == "jackknife":
            from .tpcf import pair_counts_to_corrfunc

            for task, counts in _count_local_tasks(tasks, data_blocks, random_blocks, config, rank):
                value = pair_counts_to_corrfunc(counts)
                value["npairs"] *= task.multiplicity
                local[task] = value
        else:
            from .tpcf import compute_subsample_pairs

            _log(f"Counting DD/DR for {len(tasks)} assigned subvolumes ...", config["verbose"], rank)
            if tasks:
                counts = compute_subsample_pairs(
                    [data_blocks[i] for i in tasks], random_blocks[0],
                    config["sedges"], config["mubin"], config["with_weight"],
                    config["boxsize"], config["refine_factors"], config["nthreads"],
                    config["verbose"], run_parts=("DD", "DR"),
                )
                local = {(part, global_id): counts[part + "_sub"][index]
                         for part in ("DD", "DR") for index, global_id in enumerate(tasks)}
        _log(f"Counted {len(local)} results; gathering region-labelled buffers ...", config["verbose"], rank)
    except Exception as exc:
        error = _failure(exc)
    _check_receive_allocation(comm, error, "resampling counting")
    return _gather_array_maps(comm, local, root)


def _dispatch_resampling_work(comm, packages, config, root):
    """Root announces a phase after preparing its inputs successfully."""
    _log(f"{config['method']}: tasks per rank={[len(p[0]) for p in packages]}; "
         f"threads per rank={config['nthreads']}", config["verbose"], root)
    comm.bcast(("count", config), root=root)
    return _execute_resampling_work(comm, packages, config, root)


def _count_jackknife_mpi(comm, root, pair_type, data_list, random_list, sedges,
                          mubin, with_weight, boxsize, refine_factors, nthreads,
                          verbose, ngrids):
    """Distribute the same labelled tasks as the serial Jackknife counters."""
    from .tpcf import _prepare_jackknife_tasks, extract_npairs

    tasks, data_blocks, random_blocks = _prepare_jackknife_tasks(
        pair_type, data_list, random_list, sedges, with_weight, boxsize, ngrids,
    )
    config = dict(method="jackknife", sedges=sedges, mubin=mubin,
                  with_weight=with_weight, boxsize=boxsize, refine_factors=refine_factors,
                  nthreads=nthreads, verbose=verbose)
    packages = _assign_tasks(tasks, data_blocks, random_blocks, comm.Get_size())
    results = _dispatch_resampling_work(comm, packages, config, root)
    internal, cross = dict.fromkeys(range(len(data_blocks))), {}
    # Restore serial component order before any floating-point summation.
    for task in tasks:
        if task.first == task.second:
            internal[task.first] = results[task]
        else:
            cross[task.first, task.second] = results[task]
    if pair_type != "RR":
        return internal, cross
    total = np.zeros((len(sedges) - 1, mubin), dtype=np.float64)
    for mapping in (internal, cross):
        for value in mapping.values():
            if value is not None:
                total += extract_npairs(value, with_weight, allow_zero_fallback=False).reshape(total.shape)
    return internal, cross, total.ravel()


def _count_subsample_mpi(comm, root, data_list, random, sedges, mubin,
                         with_weight, boxsize, refine_factors=(2, 2, 1),
                         nthreads=1, verbose=False, *, run_parts=("DD", "DR", "RR")):
    """Keep one shared RR call on root; distribute independent DD/DR subboxes."""
    from .tpcf import compute_subsample_pairs

    if tuple(run_parts) == ("RR",):
        return compute_subsample_pairs(
            None, random, sedges, mubin, with_weight, boxsize, refine_factors,
            nthreads, verbose, run_parts=("RR",),
        )
    if tuple(run_parts) != ("DD", "DR"):
        raise ValueError("The subsample workflow must request RR or DD/DR separately")
    size = comm.Get_size()
    assigned, loads = [[] for _ in range(size)], [0] * size
    eligible = [i for i, block in enumerate(data_list) if block is not None and len(block) >= 2]
    for index in sorted(eligible, key=lambda i: (-len(data_list[i]), i)):
        destination = min(range(size), key=lambda r: (loads[r], r))
        assigned[destination].append(index)
        n = len(data_list[index])
        loads[destination] += n * (n - 1) // 2 + n * len(random)
    shared_random = np.ascontiguousarray(random)
    packages = [(tuple(sorted(indices)),
                 {i: np.ascontiguousarray(data_list[i]) for i in sorted(indices)},
                 {0: shared_random} if indices else {}) for indices in assigned]
    config = dict(method="subsample", sedges=sedges, mubin=mubin,
                  with_weight=with_weight, boxsize=boxsize, refine_factors=refine_factors,
                  nthreads=nthreads, verbose=verbose)
    results = _dispatch_resampling_work(comm, packages, config, root)
    return {"DD_sub": {i: results.get(("DD", i)) for i in range(len(data_list))},
            "DR_sub": {i: results.get(("DR", i)) for i in range(len(data_list))},
            "RR_result": None}


def _run_resampling_mpi(method, arguments, mpicomm, root):
    """Root runs cov's shared workflow; peers service its counting phases."""
    from functools import partial
    from mpi4py import MPI

    comm = MPI.COMM_WORLD if mpicomm is None else mpicomm
    rank, size = comm.Get_rank(), comm.Get_size()
    if (not isinstance(root, (int, np.integer)) or isinstance(root, (bool, np.bool_))
            or not 0 <= root < size):
        raise ValueError("root must be a valid rank in mpicomm")
    if rank != root:
        worker_error = None
        while True:
            command, payload = comm.bcast(None, root=root)
            if command == "done":
                if payload is not None or worker_error is not None:
                    raise RuntimeError(f"MPI {method} failed: {payload or worker_error}")
                return None
            try:
                _execute_resampling_work(comm, None, payload, root)
            except Exception as exc:
                # Counting/transport preparation errors are already collective.
                # Remain in the command loop until root announces termination.
                worker_error = _failure(exc)
    result, error = None, None
    try:
        from .cov import _run_jackknife_tpCF, _run_subsample_tpCF

        _positive_integer(arguments["nthreads"], "nthreads")
        _positive_integer(arguments["mubin"], "mubin")
        _log(f"Starting {method} on {size} MPI ranks ...", arguments["verbose"], root)
        if method == "jackknife":
            count = partial(_count_jackknife_mpi, comm, root)
            counters = {"DD": lambda data, *args: count("DD", data, None, *args),
                        "DR": lambda data, random, *args: count("DR", data, random, *args),
                        "RR": lambda random, *args: count("RR", None, random, *args)}
            workflow = _run_jackknife_tpCF
        else:
            counters = {"subsample": partial(_count_subsample_mpi, comm, root)}
            workflow = _run_subsample_tpCF
        result = workflow(**arguments, pair_counters=counters)
        _log(f"{method} counting and reconstruction complete.", arguments["verbose"], root)
    except Exception as exc:
        error = _failure(exc)
    comm.bcast(("done", error), root=root)
    if error is not None:
        raise RuntimeError(f"MPI {method} failed on rank {root}: {error}")
    return result


def run_jackknife_tpCF_mpi(data, random, sedges, mubin, with_weight,
                            boxsize, ngrids, refine_factors=(2, 2, 1),
                            rr_filename=None, force_rr=False, nthreads=1,
                            verbose=False, full_output=False, *, mpicomm=None, root=0,
                            correction=None):
    """Collectively measure Jackknife samples, returning results only on root.

    Parameters and root's return structure match cov.run_jackknife_tpCF. Every
    rank calls with the same communicator/root; only root supplies catalogs and
    measurement settings. DD/RR cross tasks retain multiplicity two; DR retains
    both directions. The cubic grid requires smax <= min(boxsize / ngrids).
    Root owns partitioning, RR cache I/O, normalization and reconstruction. All
    numeric catalog/result payloads use bounded buffers, with region identities
    retained. correction=None preserves ordinary delete-one reconstruction;
    'mohammad21' applies Eq. 27 of arXiv:2109.07071 to cross deductions and their
    normalizations on root. Raw counts, transfers and RR caches are unchanged.
    nthreads is per rank. Python failures are announced to all ranks; native process deaths
    still require termination by the MPI launcher or scheduler.
    """
    arguments = dict(data=data, random=random, sedges=sedges, mubin=mubin,
                     with_weight=with_weight, boxsize=boxsize, ngrids=ngrids,
                     refine_factors=refine_factors, rr_filename=rr_filename,
                     force_rr=force_rr, nthreads=nthreads, verbose=verbose,
                     full_output=full_output, correction=correction)
    return _run_resampling_mpi("jackknife", arguments, mpicomm, root)


def run_subsample_tpCF_mpi(data, random, sedges, mubin, with_weight,
                           boxsize, ngrids, refine_factors=(2, 2, 1),
                           rr_filename=None, force_rr=False, nthreads=1,
                           verbose=False, full_output=False, *, mpicomm=None, root=0):
    """Collectively measure independent subvolumes, returning only on root.

    Parameters and return structure match cov.run_subsample_tpCF. All ranks
    call with the same communicator/root; other inputs are taken from root.
    random describes ONE subvolume and is reused without partitioning or
    shifting. Root partitions data in local coordinates, handles the single RR
    call/cache, and reconstructs samples with the serial normalization and
    self-pair rules. DD/DR subboxes are distributed together and gathered by
    global subbox ID, never summed across samples. Numeric payloads use bounded
    buffers. Empty/singleton subboxes retain None. nthreads is per rank. This
    entry adds no neighbor/smax restriction to independent-subbox counting.
    """
    arguments = dict(data=data, random=random, sedges=sedges, mubin=mubin,
                     with_weight=with_weight, boxsize=boxsize, ngrids=ngrids,
                     refine_factors=refine_factors, rr_filename=rr_filename,
                     force_rr=force_rr, nthreads=nthreads, verbose=verbose,
                     full_output=full_output)
    return _run_resampling_mpi("subsample", arguments, mpicomm, root)
