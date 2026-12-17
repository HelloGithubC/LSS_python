"""Explicit cache planning, metadata, and file I/O for Box tpCF measurements.

Pair-count files remain NumPy structured arrays loaded directly by joblib.
Measurement metadata is stored under the ``LSS_python`` namespace in
``dtype.metadata`` so existing field access and legacy readers keep working.
Final tpCF result dictionaries add one ``measurement_metadata`` key.

Pair-cache compatibility keeps only the scientific definition fields that
affect counting: pair type, periodic geometry, binning, weight mode, AP
effective geometry, and the role-specific effective weight configuration.
File paths, sizes, mtimes, and final tpCF contents are managed by the caller.
"""

import copy
from pathlib import Path
import warnings

import joblib
import numpy as np

from .weight_token import parse_mark_token


PAIR_TYPES = ("DD", "DR", "RR")
METADATA_NAMESPACE = "LSS_python"
FORMAT_VERSION = 1


class CacheMismatchError(ValueError):
    """Raised when an existing cache cannot be safely reused."""


def _plain(value):
    """Convert supported values to simple Python types for metadata storage."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return tuple(_plain(item) for item in value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_plain(item) for item in value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


def _box_tuple(boxsize, *, required=False):
    if boxsize is None:
        if required:
            raise ValueError("boxsize is required for periodic pair counting")
        return None
    box = np.asarray(boxsize, dtype=np.float64)
    if box.ndim == 0:
        box = np.repeat(box, 3)
    if box.shape != (3,) or np.any(~np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("boxsize must contain one or three finite positive lengths")
    return tuple(float(item) for item in box)


def _edges_tuple(sedges):
    edges = np.asarray(sedges, dtype=np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or np.any(~np.isfinite(edges))
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("sedges must be finite and strictly increasing")
    return tuple(float(item) for item in edges)


def build_pair_metadata(pair_type, *, periodic, boxsize, sedges, mubin,
                        with_weight, ap=None, inputs=None, data_weights=None,
                        random_weights=None):
    """Build canonical metadata for one DD, DR, or RR structured histogram."""
    if pair_type not in PAIR_TYPES:
        raise ValueError("pair_type must be DD, DR, or RR")
    if not isinstance(periodic, (bool, np.bool_)):
        raise ValueError("periodic must be boolean")
    periodic = bool(periodic)
    if not isinstance(with_weight, (bool, np.bool_)):
        raise ValueError("with_weight must be boolean")
    with_weight = bool(with_weight)
    box = _box_tuple(boxsize, required=periodic)
    inputs = {} if inputs is None else inputs
    if not isinstance(inputs, dict):
        raise ValueError("inputs metadata must be a dictionary")
    uses_data = pair_type in ("DD", "DR")
    uses_random = pair_type in ("DR", "RR")
    return {
        "format_version": FORMAT_VERSION,
        "pair_type": pair_type,
        "geometry": {
            "periodic": periodic,
            "boxsize": box,
        },
        "binning": {
            "sedges": _edges_tuple(sedges),
            "mubin": int(mubin),
        },
        "weights": {
            "with_weight": with_weight,
            "weight_type": "pair_product" if with_weight else None,
            "data": _plain(data_weights) if with_weight and uses_data else None,
            "random": _plain(random_weights) if with_weight and uses_random else None,
        },
        "ap": _plain(ap),
        "inputs": {
            "data": _plain(inputs.get("data")) if uses_data else None,
            "random": _plain(inputs.get("random")) if uses_random else None,
        },
    }


def build_measurement_metadata(*, periodic, boxsize, sedges, mubin,
                               with_weight, ap=None, inputs=None,
                               data_weights=None, random_weights=None,
                               estimator="landy_szalay"):
    """Build the metadata dictionary stored in a final tpCF result."""
    if not isinstance(periodic, (bool, np.bool_)):
        raise ValueError("periodic must be boolean")
    periodic = bool(periodic)
    if not isinstance(with_weight, (bool, np.bool_)):
        raise ValueError("with_weight must be boolean")
    with_weight = bool(with_weight)
    if not isinstance(estimator, str) or not estimator:
        raise ValueError("estimator must be a non-empty string")
    box = _box_tuple(boxsize, required=False)
    inputs = {} if inputs is None else inputs
    if not isinstance(inputs, dict):
        raise ValueError("inputs metadata must be a dictionary")
    return {
        "format_version": FORMAT_VERSION,
        "periodic": periodic,
        "boxsize": box,
        "mark_periodic": True,
        "estimator": estimator,
        "ap": _plain(ap),
        "binning": {
            "sedges": _edges_tuple(sedges),
            "mubin": int(mubin),
        },
        "weights": {
            "with_weight": with_weight,
            "data": _plain(data_weights) if with_weight else None,
            "random": _plain(random_weights) if with_weight else None,
        },
        "inputs": {
            "data": _plain(inputs.get("data")),
            "random": _plain(inputs.get("random")),
        },
    }


def attach_pair_metadata(result, metadata):
    """Attach canonical metadata to a structured ndarray via dtype.metadata."""
    if not isinstance(result, np.ndarray) or result.dtype.names is None:
        raise TypeError("pair counts must be a structured numpy array")
    existing = dict(result.dtype.metadata or {})
    existing[METADATA_NAMESPACE] = copy.deepcopy(_plain(metadata))
    base_dtype = np.dtype(result.dtype.descr)
    tagged_dtype = np.dtype(base_dtype, metadata=existing)
    return result.view(tagged_dtype)


def _metadata_namespace(result):
    metadata = getattr(result.dtype, "metadata", None) or {}
    if METADATA_NAMESPACE not in metadata:
        return None
    info = metadata[METADATA_NAMESPACE]
    if not isinstance(info, dict):
        raise CacheMismatchError(
            f"pair-count metadata namespace {METADATA_NAMESPACE!r} is malformed"
        )
    return info


def pair_weight_mode(result):
    """Return metadata weights.with_weight, or None for legacy unmarked arrays."""
    if not isinstance(result, np.ndarray):
        return None
    info = _metadata_namespace(result)
    if info is None:
        return None
    if info.get("format_version") != FORMAT_VERSION:
        raise CacheMismatchError(
            f"unsupported pair-count metadata format_version: {info.get('format_version')!r}"
        )
    weights = info.get("weights")
    if not isinstance(weights, dict) or not isinstance(weights.get("with_weight"), bool):
        raise CacheMismatchError("pair-count metadata is missing boolean weights.with_weight")
    return weights["with_weight"]


def _strict_equal(cached, requested):
    return _plain(cached) == _plain(requested)


def _mismatch(filename, details, force_hint):
    lines = [f"Cache file {filename} is incompatible with the requested measurement:"]
    for field, cached, requested in details:
        lines.append(f"  {field}: cached={cached!r}, requested={requested!r}")
    lines.append(f"Use {force_hint} to recompute and overwrite the cache.")
    return CacheMismatchError("\n".join(lines))


def _check_legacy_histogram(cached, expected, filename, force_hint):
    if not isinstance(cached, np.ndarray) or cached.dtype.names is None:
        raise _mismatch(
            filename, [("layout", "not a structured array", "structured pair histogram")],
            force_hint,
        )
    fields = ("smin", "smax", "npairs", "weightavg")
    missing = [field for field in fields if field not in cached.dtype.names]
    mu_field = "mumax" if "mumax" in cached.dtype.names else "mu_max"
    if mu_field not in cached.dtype.names:
        missing.append(mu_field)
    if missing:
        raise _mismatch(
            filename, [("fields", "missing " + ", ".join(missing), "Corrfunc pair fields")],
            force_hint,
        )
    edges = np.asarray(expected["binning"]["sedges"], dtype=np.float64)
    mubin = int(expected["binning"]["mubin"])
    expected_length = (len(edges) - 1) * mubin
    if cached.ndim != 1 or cached.size != expected_length:
        raise _mismatch(
            filename,
            [("histogram.size", int(cached.size) if cached.ndim == 1 else cached.shape,
              expected_length)],
            force_hint,
        )
    expected_smin = np.repeat(edges[:-1], mubin)
    expected_smax = np.repeat(edges[1:], mubin)
    expected_mumax = np.tile(np.arange(1, mubin + 1) / mubin, len(edges) - 1)
    if not np.array_equal(np.asarray(cached["smin"], dtype=np.float64), expected_smin):
        raise _mismatch(filename, [("binning.sedges", "smin mismatch", edges.tolist())],
                        force_hint)
    if not np.array_equal(np.asarray(cached["smax"], dtype=np.float64), expected_smax):
        raise _mismatch(filename, [("binning.sedges", "smax mismatch", edges.tolist())],
                        force_hint)
    # Legacy writers may compute i * (1 / mubin) instead of i / mubin.
    if not np.allclose(cached[mu_field], expected_mumax, rtol=1e-12, atol=0.0):
        raise _mismatch(filename, [("binning.mubin", "mu boundary mismatch", mubin)],
                        force_hint)


def check_pair_cache(cached, expected, *, filename="<cache>", force_hint="-force"):
    """Validate a cached DD/DR/RR histogram against its scientific definition.

    Returns ``"metadata"`` for validated new caches and ``"legacy"`` for
    non-periodic legacy caches reused after limited verification and a warning.
    """
    if not isinstance(cached, np.ndarray):
        raise _mismatch(filename, [("result", type(cached).__name__, "structured numpy array")],
                        force_hint)
    try:
        info = _metadata_namespace(cached)
    except CacheMismatchError as exc:
        raise _mismatch(filename, [("metadata", str(exc), "valid pair metadata")],
                        force_hint) from exc
    periodic_expected = bool(expected["geometry"]["periodic"])
    if info is None:
        if periodic_expected:
            raise _mismatch(
                filename,
                [("geometry.periodic", "missing LSS_python metadata", True)],
                force_hint,
            )
        _check_legacy_histogram(cached, expected, filename, force_hint)
        if (not expected["weights"]["with_weight"]
                and np.any(cached["weightavg"] != 0)):
            raise _mismatch(
                filename,
                [("weights.with_weight", "nonzero weightavg assumed weighted", False)],
                force_hint,
            )
        warnings.warn(
            f"Reusing legacy non-periodic pair cache {filename} without full metadata; "
            "only the histogram binning was checked.",
            RuntimeWarning, stacklevel=3,
        )
        return "legacy"

    if info.get("format_version") != FORMAT_VERSION:
        raise _mismatch(
            filename,
            [("format_version", info.get("format_version"), FORMAT_VERSION)],
            force_hint,
        )
    try:
        cached_geometry = info["geometry"]
        cached_binning = info["binning"]
        cached_weights = info["weights"]
    except (KeyError, TypeError) as exc:
        raise _mismatch(filename, [("metadata", "missing required fields", "pair metadata")],
                        force_hint) from exc
    if (not isinstance(cached_geometry, dict) or not isinstance(cached_binning, dict)
            or not isinstance(cached_weights, dict)):
        raise _mismatch(filename, [("metadata", "malformed fields", "pair metadata")],
                        force_hint)

    details = []

    def add_if_different(field, cached_value, requested_value):
        if not _strict_equal(cached_value, requested_value):
            details.append((field, cached_value, requested_value))

    add_if_different("pair_type", info.get("pair_type"), expected["pair_type"])
    add_if_different("geometry.periodic", cached_geometry.get("periodic"),
                     expected["geometry"]["periodic"])
    if periodic_expected:
        add_if_different("geometry.boxsize", cached_geometry.get("boxsize"),
                         expected["geometry"]["boxsize"])
    add_if_different("binning.mubin", cached_binning.get("mubin"),
                     expected["binning"]["mubin"])
    add_if_different("binning.sedges", cached_binning.get("sedges"),
                     expected["binning"]["sedges"])
    add_if_different("weights.with_weight", cached_weights.get("with_weight"),
                     expected["weights"]["with_weight"])
    add_if_different("ap", info.get("ap"), expected.get("ap"))

    pair_type = expected["pair_type"]
    if expected["weights"]["with_weight"]:
        if pair_type in ("DD", "DR"):
            add_if_different("weights.data", cached_weights.get("data"),
                             expected["weights"].get("data"))
        if pair_type in ("DR", "RR"):
            add_if_different("weights.random", cached_weights.get("random"),
                             expected["weights"].get("random"))

    if details:
        raise _mismatch(filename, details, force_hint)
    return "metadata"


def save_pair_counts(filename, result, metadata=None):
    """Attach metadata when supplied and save a pair histogram with joblib."""
    path = Path(filename)
    if metadata is not None:
        result = attach_pair_metadata(result, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result


def save_tpcf_result(filename, result, measurement_metadata=None):
    """Attach measurement metadata and save a final tpCF dictionary."""
    path = Path(filename)
    if measurement_metadata is not None:
        result["measurement_metadata"] = copy.deepcopy(_plain(measurement_metadata))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result


def inspect_npy_info(filename):
    """Read .npy dtype and shape without materializing the catalog array."""
    path = Path(filename)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        if array.dtype.names is not None:
            raise ValueError(f"{path} must be a plain numeric array, not structured")
        return np.dtype(array.dtype), tuple(int(item) for item in array.shape)
    finally:
        del array


def common_precision(*dtypes):
    """Apply prepare_catalogs' common precision rule to file dtypes."""
    dtype = np.result_type(*dtypes)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        dtype = np.dtype("float64")
    return np.dtype(dtype)


def file_identity(filename, dtype=None):
    """Return canonical path, size, mtime_ns and effective counting precision."""
    path = Path(filename)
    stat = path.stat()
    identity = {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if dtype is not None:
        identity["dtype"] = str(np.dtype(dtype))
    return identity


def box_weight_configs(args):
    """Return role-specific data/random weight metadata for plain Box CLIs."""
    if not args.with_weight:
        return None, None
    data_weights = {
        "mark_periodic": True,
        "mark_source": "input_catalog",
        "weight_token": args.weight_token,
        "weight_method": args.weight_method,
        "weight_power": args.weight_power_text,
        "weight_set_one": bool(args.set_weight_to_one),
        "gradient_divide_by_rho": (
            bool(args.divide_by_rho)
            if parse_mark_token(args.weight_method).kind == "gn" else None
        ),
    }
    random_weights = {
        "set_weight_to_one": bool(args.set_weight_to_one),
        "source": "unit" if args.set_weight_to_one else "catalog",
    }
    return data_weights, random_weights


def build_box_expected_metadata(args, sedges, *, only_run_rr=False):
    """Build shared expected metadata for serial and MPI ordinary Box CLIs."""
    random_dtype, _ = inspect_npy_info(args.random_filename)
    if random_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("catalogs must contain float32 or float64 values")
    if only_run_rr:
        data_identity = None
        effective_dtype = random_dtype
    else:
        data_dtype, _ = inspect_npy_info(args.data_filename)
        if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("catalogs must contain float32 or float64 values")
        effective_dtype = common_precision(data_dtype, random_dtype)
        data_identity = file_identity(args.data_filename, effective_dtype)
    random_identity = file_identity(args.random_filename, effective_dtype)
    data_weights, random_weights = box_weight_configs(args)
    context = {
        "ap": None,
        "inputs": {"data": data_identity, "random": random_identity},
        "data_weights": data_weights,
        "random_weights": random_weights,
    }
    parts = ("RR",) if only_run_rr else PAIR_TYPES
    expected = {
        name: build_pair_metadata(
            name, periodic=args.periodic, boxsize=args.boxsize,
            sedges=sedges, mubin=args.mubin, with_weight=args.with_weight,
            ap=context["ap"], inputs=context["inputs"],
            data_weights=context["data_weights"],
            random_weights=context["random_weights"],
        )
        for name in parts
    }
    expected_tpcf = None
    if not only_run_rr:
        expected_tpcf = build_measurement_metadata(
            periodic=args.periodic, boxsize=args.boxsize,
            sedges=sedges, mubin=args.mubin, with_weight=args.with_weight,
            ap=context["ap"], inputs=context["inputs"],
            data_weights=context["data_weights"],
            random_weights=context["random_weights"],
        )
    return expected, expected_tpcf, context


def build_analytic_expected_metadata(args, sedges):
    """Build expected metadata for the random-free analytic-RR Box CLI."""
    data_dtype, _ = inspect_npy_info(args.data_filename)
    if data_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("catalogs must contain float32 or float64 values")
    data_identity = file_identity(args.data_filename, data_dtype)
    data_weights, _ = box_weight_configs(args)
    context = {
        "ap": None,
        "inputs": {"data": data_identity, "random": None},
        "data_weights": data_weights,
        "random_weights": None,
    }
    expected_dd = build_pair_metadata(
        "DD", periodic=True, boxsize=args.boxsize, sedges=sedges,
        mubin=args.mubin, with_weight=args.with_weight, ap=None,
        inputs=context["inputs"], data_weights=data_weights,
        random_weights=None,
    )
    expected_tpcf = build_measurement_metadata(
        periodic=True, boxsize=args.boxsize, sedges=sedges, mubin=args.mubin,
        with_weight=args.with_weight, ap=None, inputs=context["inputs"],
        data_weights=data_weights, random_weights=None,
        estimator="dd_rr_analytic",
    )
    return expected_dd, expected_tpcf, context


def plan_pair_cache(pair_paths, expected_metadata, *, force, force_rr,
                    save_dd_dr, only_run_rr=False, verbose=False,
                    pair_types=PAIR_TYPES):
    """Build root cache reuse/computation plans without reading catalogs.

    Existing final tpCF files are skipped by the caller using path existence and
    force flags. Pair caches are loaded only when they are actually reused.
    ``pair_types`` selects the subset of DD/DR/RR considered, allowing DD-only
    analytic measurements to reuse the same planning logic.
    """
    pair_types = tuple(pair_types)
    if not pair_types or any(name not in PAIR_TYPES for name in pair_types):
        raise ValueError("pair_types must be a non-empty subset of DD, DR, RR")
    state = {"counts": {}, "parts": [], "outputs": {}}
    if only_run_rr:
        rr_path = None if pair_paths.get("RR") is None else Path(pair_paths["RR"])
        if rr_path.exists() and not force_rr:
            print(f"Loading existing RR from {rr_path}", flush=True)
            cached = joblib.load(rr_path)
            check_pair_cache(
                cached, expected_metadata["RR"], filename=rr_path,
                force_hint="--force_rr",
            )
            state["skip"] = f"RR file {rr_path} exists, skipping"
            return state
        state["parts"] = ["RR"]
        state["outputs"]["RR"] = rr_path
        if verbose:
            reason = "forced recomputation" if force_rr else "cache missing"
            print(f"       RR: {reason} -> {rr_path}", flush=True)
        return state

    for name in pair_types:
        path_value = pair_paths.get(name)
        path = None if path_value is None else Path(path_value)
        force_part = force_rr if name == "RR" else force
        if path is not None and path.exists() and not force_part:
            print(f"Loading existing {name} from {path}", flush=True)
            cached = joblib.load(path)
            check_pair_cache(
                cached, expected_metadata[name], filename=path,
                force_hint="--force_rr" if name == "RR" else "-force",
            )
            state["counts"][name] = cached
        else:
            state["parts"].append(name)
            if name == "RR" or save_dd_dr:
                state["outputs"][name] = path
            if verbose:
                reason = "forced recomputation" if force_part else "cache missing"
                print(
                    f"       {name}: {reason}; "
                    f"save={state['outputs'].get(name, 'disabled')}",
                    flush=True,
                )
    return state
