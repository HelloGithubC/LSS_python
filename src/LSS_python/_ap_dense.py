"""Shared preparation and reconstruction for dense AP conversion."""

import copy
from dataclasses import dataclass

import numpy as np

from .base import DA, Hz_w0wa


CONVERT_ALGORITHMS = ("polygon", "curved_gauss8", "curved_analytic")


def validate_algorithm(name):
    if name not in CONVERT_ALGORITHMS:
        raise ValueError(f"convert_algorithm must be one of {CONVERT_ALGORITHMS}, got {name!r}")


@dataclass(frozen=True)
class APGeometry:
    redshift: float
    Hz_f: float
    Hz_m: float
    DA_f: float
    DA_m: float

    @property
    def alpha_perp(self):
        if self.redshift == 0.0:
            # DA(z) tends to c*z/H0, so its ratio has the same limit as H_f/H_m.
            return self.alpha_parallel
        return self.DA_m / self.DA_f

    @property
    def alpha_parallel(self):
        return self.Hz_f / self.Hz_m


def normalize_background_inputs(redshift, omega_mf, w_f, omega_mm, w_m, wa_f=0., wa_m=0.):
    """Use the same finite-input, redshift and constant-w policy for both routes."""
    if wa_f is None or wa_m is None:
        wa_f = wa_m = 0.
    parameters = np.asarray([redshift, omega_mf, w_f, omega_mm, w_m, wa_f, wa_m], dtype=float)
    if not np.all(np.isfinite(parameters)) or redshift < 0:
        raise ValueError("Cosmological parameters must be finite and redshift must be nonnegative")
    return float(redshift), wa_f, wa_m


def ap_geometry(redshift, omega_mf, w_f, omega_mm, w_m, wa_f=0., wa_m=0.):
    """Evaluate each distance/rate once, including the constant-w fallback."""
    z, wa_f, wa_m = normalize_background_inputs(redshift, omega_mf, w_f, omega_mm, w_m, wa_f, wa_m)
    if z == 0.0:
        hubble_constant = float(Hz_w0wa(z, omega_mf, w_f, wa_f))
        return APGeometry(z, hubble_constant, hubble_constant, 0.0, 0.0)
    geometry = APGeometry(z, float(Hz_w0wa(z, omega_mf, w_f, wa_f)),
                          float(Hz_w0wa(z, omega_mm, w_m, wa_m)),
                          float(DA(z, omega_mf, w_f, wa_f)), float(DA(z, omega_mm, w_m, wa_m)))
    backgrounds = np.array([geometry.Hz_f, geometry.Hz_m, geometry.DA_f, geometry.DA_m])
    if not np.all(np.isfinite(backgrounds)) or np.any(backgrounds <= 0):
        raise RuntimeError("Invalid AP mapping inputs: distances/rates must be finite and positive")
    return geometry


def grid_shape(shape, name):
    if len(shape) != 2 or any(isinstance(v, (bool, np.bool_)) or
                              not isinstance(v, (int, np.integer)) or v <= 0 for v in shape):
        raise ValueError(f"{name} must contain two positive integers")
    if max(shape) > np.iinfo(np.int32).max:
        raise ValueError(f"{name} exceeds native index limits")
    return tuple(map(int, shape))


def validate_mapping(data, cosmos_tuple, bins, bounds, window, convert_algorithm, nthreads=1):
    """Adapt the historical distance/rate tuple to the ratio-only kernels."""
    validate_algorithm(convert_algorithm)
    data = np.ascontiguousarray(data, dtype=np.float64)
    if data.ndim != 3 or min(data.shape) < 1 or not np.all(np.isfinite(data)):
        raise ValueError("Pair counts must be a finite, nonempty (source_s, source_mu, channels) array")
    if len(bins) != 4:
        raise ValueError("smu_bin_tuple must contain four integers")
    source_shape = grid_shape((bins[0], bins[2]), "source shape")
    target_shape = grid_shape((bins[1], bins[3]), "target shape")
    if data.shape[:2] != source_shape:
        raise ValueError("Input shape does not match the declared source grid")
    background = np.asarray(cosmos_tuple, dtype=float)
    if background.shape != (4,) or not np.all(np.isfinite(background)) or np.any(background <= 0):
        raise RuntimeError("Invalid AP mapping inputs: distances/rates must be finite and positive")
    alpha_perp, alpha_parallel = background[3] / background[2], background[0] / background[1]
    if not np.all(np.isfinite([alpha_perp, alpha_parallel])) or min(alpha_perp, alpha_parallel) <= 0:
        raise RuntimeError("Invalid AP mapping inputs: AP factors must be finite and positive")
    bounds, window = np.asarray(bounds, dtype=float), np.asarray(window, dtype=float)
    if bounds.shape != (4,) or window.shape != (4,) or not np.all(np.isfinite(bounds)) or not np.all(np.isfinite(window)):
        raise ValueError("Grid and mapping bounds must contain four finite values")
    if not 0 <= bounds[0] < bounds[1] or not 0 <= bounds[2] < bounds[3] <= 1:
        raise ValueError("Invalid s/mu grid bounds")
    if window[1] < window[0] or not 0 <= window[2] <= window[3] <= 1:
        raise ValueError("Invalid AP mapping bounds")
    if isinstance(nthreads, (bool, np.bool_)) or not isinstance(nthreads, (int, np.integer)) or nthreads < 1:
        raise ValueError("nthreads must be a positive integer")
    return data, float(alpha_perp), float(alpha_parallel), target_shape, bounds[:2], bounds[2:], window


def validate_xismu(source, assistant=None):
    source_shape = grid_shape((source.sbin, source.mubin), "source shape")
    if not np.isfinite(source.smax) or source.smax <= 0:
        raise ValueError("Source smax must be finite and positive")
    for name in ("DD", "DR", "RR"):
        counts, norm = getattr(source, name, None), getattr(source, name + "norm", None)
        if counts is None or np.shape(counts) != source_shape or not np.all(np.isfinite(counts)):
            raise ValueError(f"Source {name} must be finite with shape {source_shape}")
        if norm is None or not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"Source {name}norm must be finite and positive")
    if assistant is None:
        return None
    shape = grid_shape((assistant.sbin, assistant.mubin), "assistant shape")
    if not np.isfinite(assistant.smax) or not np.isclose(source.smax, assistant.smax, rtol=0, atol=1e-12):
        raise ValueError("Source and assistant must share the same smax")
    for name in ("S", "Mu"):
        coordinate = getattr(assistant, name, None)
        if coordinate is None or np.shape(coordinate) != shape or not np.all(np.isfinite(coordinate)):
            raise ValueError(f"Assistant {name} must be finite with shape {shape}")
    return shape


def convert_xismu(source, geometry, sbin2, mubin2, smin_mapping, smax_mapping,
                  assistant, c_api, convert_algorithm):
    """Map normalized pair counts and reconstruct an independent xismu object."""
    validate_algorithm(convert_algorithm)
    assistant_shape = validate_xismu(source, assistant)
    shape = grid_shape((sbin2, mubin2), "target shape")
    if assistant_shape is not None and shape != assistant_shape:
        raise ValueError("Output shape must match the assistant grid")
    if c_api:
        from .CPP.AP import mapping_smudata_dense_cpp as mapper
    else:
        from ._AP_core import mapping_smudata_dense as mapper
    data = np.stack([source.DD, source.DR, source.RR], axis=-1)
    # The mapper's background tuple encodes only the two AP ratios.
    background_ratios = (geometry.alpha_parallel, 1.0, 1.0, geometry.alpha_perp)
    mapped = mapper(data, background_ratios,
                    (source.sbin, sbin2, source.mubin, mubin2), (0., float(source.smax), 0., 1.),
                    (smin_mapping, smax_mapping, 0., 1.), convert_algorithm=convert_algorithm)
    if assistant is None:
        s = (np.arange(sbin2) + .5) * source.smax / sbin2
        mu = (np.arange(mubin2) + .5) / mubin2
        S, Mu = np.meshgrid(s, mu, indexing="ij")
    else:
        S, Mu = np.array(assistant.S, copy=True), np.array(assistant.Mu, copy=True)
    from .xismu import xismu
    result = xismu(smax=source.smax, sbin=sbin2, mubin=mubin2,
                   DDnorm=source.DDnorm, DRnorm=source.DRnorm, RRnorm=source.RRnorm,
                   DD=mapped[:, :, 0] * source.DDnorm, DR=mapped[:, :, 1] * source.DRnorm,
                   RR=mapped[:, :, 2] * source.RRnorm, S=S, Mu=Mu,
                   **{name: getattr(source, name, None) for name in ("sum_wd", "sum_wr", "sum_wd2", "sum_wr2")})
    result.s_array, result.mu_array = np.nanmean(S, axis=1), np.nanmean(Mu, axis=0)
    return result


def _require_uniform_s_edges(edges, smax, sbin, name):
    """Require uniform s bin edges over [0, smax] matching the declared grid."""
    if edges is None:
        raise ValueError(f"{name} sedges must be set for AP conversion")
    edges = np.asarray(edges, dtype=float)
    expected = np.linspace(0.0, float(smax), int(sbin) + 1)
    tolerance = 1e-9 * max(1.0, abs(float(smax)))
    if (edges.shape != expected.shape or not np.all(np.isfinite(edges))
            or not np.allclose(edges, expected, rtol=0.0, atol=tolerance)):
        raise ValueError(f"{name} sedges must be uniform over [0, smax]")


def _require_uniform_mu_edges(muedges, mubin, name):
    """Require uniform mu bin edges over [0, 1] matching the declared grid."""
    if muedges is None:
        raise ValueError(f"{name} muedges must be set for AP conversion")
    muedges = np.asarray(muedges, dtype=float)
    expected = np.linspace(0.0, 1.0, int(mubin) + 1)
    if (muedges.shape != expected.shape or not np.all(np.isfinite(muedges))
            or not np.allclose(muedges, expected, rtol=0.0, atol=1e-9)):
        raise ValueError(f"{name} muedges must be uniform over [0, 1]")


def validate_xismu_analytic(source, assistant=None):
    """Validate an analytic-RR source and optional dense target grid.

    Analytic results carry no DR channel. Uniform s/mu grids are required
    because the dense mapper assumes uniform source and target cells. The
    source metadata must describe a plain periodic measurement
    (``estimator == "dd_rr_analytic"``, ``periodic is True``, ``ap is None``)
    with a finite positive three-axis ``boxsize``.
    """
    source_shape = grid_shape((source.sbin, source.mubin), "source shape")
    if not np.isfinite(source.smax) or source.smax <= 0:
        raise ValueError("Source smax must be finite and positive")
    metadata = getattr(source, "measurement_metadata", None)
    if not isinstance(metadata, dict):
        raise ValueError("Source measurement_metadata is required for analytic AP conversion")
    if metadata.get("estimator") != "dd_rr_analytic":
        raise ValueError("Source estimator must be 'dd_rr_analytic'")
    if metadata.get("periodic") is not True:
        raise ValueError("Source must be a periodic measurement")
    if metadata.get("ap") is not None:
        raise ValueError(
            "Source already carries AP metadata; convert a plain fiducial-frame measurement"
        )
    try:
        box_array = np.asarray(metadata.get("boxsize"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Source boxsize must contain three finite positive lengths") from exc
    if (box_array.shape != (3,) or not np.all(np.isfinite(box_array))
            or np.any(box_array <= 0)):
        raise ValueError("Source boxsize must contain three finite positive lengths")
    for name in ("DD", "RR"):
        counts, norm = getattr(source, name, None), getattr(source, name + "norm", None)
        if counts is None or np.shape(counts) != source_shape or not np.all(np.isfinite(counts)):
            raise ValueError(f"Source {name} must be finite with shape {source_shape}")
        if norm is None or not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"Source {name}norm must be finite and positive")
    if float(source.DDnorm) != float(source.RRnorm):
        raise ValueError("Analytic results require equal DDnorm and RRnorm")
    _require_uniform_s_edges(getattr(source, "sedges", None), source.smax, source.sbin, "Source")
    _require_uniform_mu_edges(getattr(source, "muedges", None), source.mubin, "Source")
    if assistant is None:
        return None
    shape = grid_shape((assistant.sbin, assistant.mubin), "assistant shape")
    if not np.isfinite(assistant.smax) or not np.isclose(source.smax, assistant.smax, rtol=0, atol=1e-12):
        raise ValueError("Source and assistant must share the same smax")
    for name in ("S", "Mu"):
        coordinate = getattr(assistant, name, None)
        if coordinate is None or np.shape(coordinate) != shape or not np.all(np.isfinite(coordinate)):
            raise ValueError(f"Assistant {name} must be finite with shape {shape}")
    _require_uniform_s_edges(getattr(assistant, "sedges", None), assistant.smax, assistant.sbin, "Assistant")
    _require_uniform_mu_edges(getattr(assistant, "muedges", None), assistant.mubin, "Assistant")
    return shape


def analytic_target_boxsize(source, geometry):
    """Return the AP-scaled three-axis box for an analytic source."""
    box = np.asarray(source.measurement_metadata["boxsize"], dtype=float)
    return box * np.array([geometry.alpha_perp, geometry.alpha_perp, geometry.alpha_parallel])


def _analytic_ap_metadata(source_box, target_box, redshift, fiducial_values, modify_values):
    return {
        "fiducial_values": None if fiducial_values is None else tuple(float(v) for v in fiducial_values),
        "modify_values": None if modify_values is None else tuple(float(v) for v in modify_values),
        "redshift": float(redshift),
        "boxsize_original": tuple(float(v) for v in source_box),
        "boxsize_transformed": tuple(float(v) for v in target_box),
    }


def _converted_analytic_metadata(source, target_sedges, target_mubin, target_box, ap):
    metadata = copy.deepcopy(source.measurement_metadata)
    metadata["format_version"] = metadata.get("format_version", 1)
    metadata["periodic"] = True
    metadata["boxsize"] = tuple(float(item) for item in target_box)
    metadata["mark_periodic"] = metadata.get("mark_periodic", True)
    metadata["estimator"] = "dd_rr_analytic"
    metadata["ap"] = ap
    metadata["binning"] = {
        "sedges": tuple(float(item) for item in target_sedges),
        "mubin": int(target_mubin),
    }
    return metadata


def _reconstruct_analytic(source, mapped_dd, target_sedges, target_mubin, target_box,
                          S, Mu, geometry, fiducial_values, modify_values):
    """Build the converted analytic result from mapped normalized DD."""
    from .tpcf import analytic_rr_box
    from .xismu import xismu_analytic

    sbin2, mubin2 = mapped_dd.shape
    target_sedges = np.asarray(target_sedges, dtype=float)
    rr_counts = analytic_rr_box(
        target_sedges, target_mubin, target_box, source.DDnorm,
    ).reshape((sbin2, mubin2))
    result = xismu_analytic(
        smax=source.smax, sbin=sbin2, mubin=mubin2,
        DDnorm=source.DDnorm, RRnorm=source.RRnorm,
        S=S, Mu=Mu,
        DD=mapped_dd * source.DDnorm, RR=rr_counts,
        sum_wd=getattr(source, "sum_wd", None),
        sum_wd2=getattr(source, "sum_wd2", None),
    )
    result.sedges = target_sedges.copy()
    result.muedges = np.linspace(0.0, 1.0, mubin2 + 1)
    result.s_array = np.asarray(np.nanmean(S, axis=1))
    result.mu_array = np.asarray(np.nanmean(Mu, axis=0))
    result.with_weight = bool(getattr(source, "with_weight", False))
    result.weight_metadata = copy.deepcopy(getattr(source, "weight_metadata", {}) or {})
    source_box = np.asarray(source.measurement_metadata["boxsize"], dtype=float)
    ap = _analytic_ap_metadata(source_box, target_box, geometry.redshift,
                               fiducial_values, modify_values)
    result.measurement_metadata = _converted_analytic_metadata(
        source, target_sedges, mubin2, target_box, ap,
    )
    return result


def convert_xismu_analytic(source, geometry, sbin2, mubin2, smin_mapping, smax_mapping,
                           assistant, c_api, convert_algorithm, *,
                           fiducial_values=None, modify_values=None):
    """Map the normalized DD channel and rebuild with exact target-grid RR."""
    validate_algorithm(convert_algorithm)
    if assistant is None:
        raise ValueError("Assistant xismu is required for dense analytic conversion")
    assistant_shape = validate_xismu_analytic(source, assistant)
    shape = grid_shape((sbin2, mubin2), "target shape")
    if assistant_shape is not None and shape != assistant_shape:
        raise ValueError("Output shape must match the assistant grid")
    if c_api:
        from .CPP.AP import mapping_smudata_dense_cpp as mapper
    else:
        from ._AP_core import mapping_smudata_dense as mapper
    data = np.ascontiguousarray(source.DD[:, :, np.newaxis], dtype=np.float64)
    # The mapper's background tuple encodes only the two AP ratios.
    background_ratios = (geometry.alpha_parallel, 1.0, 1.0, geometry.alpha_perp)
    mapped = mapper(data, background_ratios,
                    (source.sbin, sbin2, source.mubin, mubin2),
                    (0., float(source.smax), 0., 1.),
                    (smin_mapping, smax_mapping, 0., 1.), convert_algorithm=convert_algorithm)
    target_box = analytic_target_boxsize(source, geometry)
    target_sedges = np.asarray(assistant.sedges, dtype=float)
    S, Mu = np.array(assistant.S, copy=True), np.array(assistant.Mu, copy=True)
    return _reconstruct_analytic(
        source, mapped[:, :, 0], target_sedges, int(assistant.mubin), target_box,
        S, Mu, geometry, fiducial_values, modify_values,
    )


def _validate_simple_support(source, geometry, smin_mapping, smax_mapping):
    """Reject simple mappings whose inverse coordinates leave the source grid.

    The legacy simple kernel interpolates at inverse-mapped coordinates and
    indexes ``int(s1) + 1`` and ``int(mu1_scaled)`` without bounds checks, so
    out-of-range points would read outside the source array. Reproduce the
    kernel's coordinate computation and require coordinates inside the grid.
    """
    s2_values = np.arange(smin_mapping, smax_mapping, 1, dtype=np.float64)
    if len(s2_values) == 0:
        raise ValueError("smin_mapping and smax_mapping select no target s bins")
    mu2_values = np.arange(source.mubin) * (1.0 / source.mubin)
    alpha_perp = geometry.DA_f / geometry.DA_m
    alpha_parallel = geometry.Hz_m / geometry.Hz_f
    s2 = s2_values[:, None]
    mu2 = mu2_values[None, :]
    s_r = s2 * mu2
    s_p = s2 * np.sqrt(1.0 - mu2 * mu2)
    s1 = np.hypot(alpha_perp * s_p, alpha_parallel * s_r)
    mu1_scaled = alpha_parallel * s_r / s1 * source.mubin
    if (np.any(s1 >= source.sbin - 1) or np.any(mu1_scaled >= source.mubin)
            or np.any(mu1_scaled < 0)):
        raise ValueError(
            "Simple analytic conversion maps outside the source grid; "
            "reduce smax_mapping or enlarge the source sbin/mubin"
        )


def convert_xismu_analytic_simple(source, geometry, smin_mapping, smax_mapping, *,
                                  fiducial_values=None, modify_values=None):
    """Interpolate the dimensionless 1+xi field; exact RR uses the target box.

    The legacy simple kernel point-interpolates its input at inverse-mapped
    coordinates without bin-volume scaling. Interpolating raw DD counts would
    multiply 1+xi by a spurious ``(s1/s2)^2 * V_B/V_A`` factor against the
    exact target-grid RR (the LS route cancels it only because all three
    channels are interpolated together). The kernel therefore runs on the
    dimensionless field ``DD / RR_exact`` evaluated on the source grid, and the
    interpolated field is re-weighted by the exact target-grid RR.
    """
    from .tpcf import analytic_rr_box

    validate_xismu_analytic(source)
    sedges = np.asarray(source.sedges, dtype=float)
    expected = np.arange(source.sbin + 1, dtype=float)
    if sedges.shape != expected.shape or not np.allclose(sedges, expected, rtol=0.0, atol=1e-9):
        raise ValueError("Simple analytic conversion requires unit-width s binning starting at 0")
    if (not np.isfinite(smin_mapping) or not np.isfinite(smax_mapping)
            or smin_mapping < 0 or smin_mapping >= smax_mapping
            or smax_mapping > source.sbin):
        raise ValueError("smin_mapping and smax_mapping must satisfy 0 <= smin < smax <= sbin")
    source_box = np.asarray(source.measurement_metadata["boxsize"], dtype=float)
    source_rr = analytic_rr_box(sedges, source.mubin, source_box, source.DDnorm).reshape(source.DD.shape)
    if np.any(source_rr <= 0.0):
        raise ValueError("Simple analytic conversion requires positive source RR in every bin")
    field = np.ascontiguousarray((source.DD * source.DDnorm) / source_rr, dtype=np.float64)
    field = field[:, :, np.newaxis]
    if geometry.redshift == 0.0:
        mapped_field = field
    else:
        _validate_simple_support(source, geometry, smin_mapping, smax_mapping)
        from ._AP_core import mapping_smudata_to_another_cosmology_simple
        mapped_field = mapping_smudata_to_another_cosmology_simple(
            field, geometry.DA_f, geometry.DA_m, geometry.Hz_f, geometry.Hz_m,
            deltamu=1.0 / source.mubin, max_mubin=source.mubin,
            smin_mapping=smin_mapping, smax_mapping=smax_mapping,
        )
    target_box = analytic_target_boxsize(source, geometry)
    target_rr = analytic_rr_box(sedges, source.mubin, target_box, source.DDnorm).reshape(source.DD.shape)
    mapped_dd = mapped_field[:, :, 0] * target_rr / source.DDnorm
    S = np.array(source.S, copy=True)
    Mu = np.array(source.Mu, copy=True)
    return _reconstruct_analytic(
        source, mapped_dd, sedges, int(source.mubin), target_box,
        S, Mu, geometry, fiducial_values, modify_values,
    )
