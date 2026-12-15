from Corrfunc.theory import DDsmu
from Corrfunc.mocks import DDsmu_mocks

import numpy as np


def normalize_boxsize(boxsize, *, required=False):
    """Return a normalized three-axis float64 box length array."""
    if boxsize is None:
        if required:
            raise ValueError("boxsize is required for periodic pair counting")
        return None
    box = np.asarray(boxsize, dtype=np.float64)
    if box.ndim == 0:
        box = np.repeat(box, 3)
    if box.shape != (3,) or np.any(~np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("boxsize must contain one or three finite positive lengths")
    return box


def wrap_periodic_positions(catalog, boxsize):
    """Wrap catalog coordinates into [0, L) for periodic counting.

    The input array is never modified. Weight columns are preserved. If no
    coordinate needs wrapping, the original array is returned. This preparation
    is intended to run once before serial or block counting, not per block task.
    """
    if catalog is None:
        return None
    box = normalize_boxsize(boxsize, required=True)
    positions = catalog[:, :3]
    if len(positions) == 0:
        return catalog
    if np.all(positions.min(axis=0) >= 0.0) and np.all(positions.max(axis=0) < box):
        return catalog
    result = catalog.copy()
    wrapped = np.mod(positions.astype(np.float64, copy=False), box)
    wrapped = wrapped.astype(catalog.dtype, copy=False)
    # A value just below the upper edge can round up to the box length when
    # written in the catalog precision; wrap those values to zero.
    overflow = wrapped.astype(np.float64, copy=False) >= box
    if np.any(overflow):
        wrapped = wrapped.copy()
        wrapped[overflow] = 0.0
    result[:, :3] = wrapped
    return result


def call_DDsmu(data1, data2, sedges, mubin, with_weight, boxsize=None,
                refine_factors=(2, 2, 1), nthreads=1, autocorr=True, verbose=False,
                *, periodic=False, prepared=False):
    """
    Unified wrapper for Corrfunc.theory.DDsmu serial and MPI counting calls.

    ``periodic`` controls only the pair-counting boundary condition. Periodic
    calls require a finite positive scalar or three-axis ``boxsize`` and a
    largest separation strictly smaller than half the shortest box side.
    Non-periodic calls accept ``boxsize=None``. When ``prepared=True`` the
    coordinates must already be wrapped into [0, L) by the preparation stage;
    otherwise a direct periodic call wraps each supplied catalog once.
    """
    if not isinstance(periodic, (bool, np.bool_)):
        raise ValueError("periodic must be boolean")
    periodic = bool(periodic)
    x_refine_factor, y_refine_factor, z_refine_factor = refine_factors

    if periodic:
        box = normalize_boxsize(boxsize, required=True)
        edges = np.asarray(sedges, dtype=np.float64)
        if edges.ndim != 1 or len(edges) < 2 or np.any(~np.isfinite(edges)):
            raise ValueError("sedges must be a finite one-dimensional array")
        if edges[-1] >= 0.5 * np.min(box):
            raise ValueError(
                "periodic pair counting requires smax < min(boxsize) / 2"
            )
        if not prepared:
            data1 = wrap_periodic_positions(data1, box)
        if not autocorr:
            if data2 is None:
                raise ValueError("data2 is required for cross-correlation")
            if not prepared:
                data2 = wrap_periodic_positions(data2, box)
        count_boxsize = box
    else:
        if boxsize is not None:
            count_boxsize = normalize_boxsize(boxsize)
        else:
            count_boxsize = None

    kwargs = dict(
        nthreads=nthreads,
        binfile=sedges,
        mu_max=1.0,
        nmu_bins=mubin,
        X1=data1[:, 0],
        Y1=data1[:, 1],
        Z1=data1[:, 2],
        verbose=verbose,
        periodic=periodic,
        xbin_refine_factor=x_refine_factor,
        ybin_refine_factor=y_refine_factor,
        zbin_refine_factor=z_refine_factor,
    )
    if count_boxsize is not None:
        kwargs["boxsize"] = count_boxsize
    if with_weight:
        kwargs["weights1"] = data1[:, 3]
        kwargs["weight_type"] = "pair_product"
    if not autocorr:
        kwargs.update(
            X2=data2[:, 0],
            Y2=data2[:, 1],
            Z2=data2[:, 2],
        )
        if with_weight:
            kwargs["weights2"] = data2[:, 3]

    return DDsmu(autocorr, **kwargs)


def call_DDsmu_mocks(data1, data2, sedges, mubin,
                     refine_factors=(2, 2, 1), nthreads=1,
                     autocorr=True, cosmology=1, verbose=False):
    """Wrapper for Corrfunc.mocks.DDsmu_mocks using comoving distance in column 2."""
    x_refine_factor, y_refine_factor, z_refine_factor = refine_factors
    kwargs = dict(
        cosmology=cosmology,
        nthreads=nthreads,
        binfile=sedges,
        mu_max=1.0,
        nmu_bins=mubin,
        RA1=data1[:, 0],
        DEC1=data1[:, 1],
        CZ1=data1[:, 2],
        weights1=data1[:, 3],
        weight_type="pair_product",
        is_comoving_dist=True,
        verbose=verbose,
        xbin_refine_factor=x_refine_factor,
        ybin_refine_factor=y_refine_factor,
        zbin_refine_factor=z_refine_factor,
    )
    if not autocorr:
        kwargs.update(
            RA2=data2[:, 0],
            DEC2=data2[:, 1],
            CZ2=data2[:, 2],
            weights2=data2[:, 3],
        )
    return DDsmu_mocks(autocorr, **kwargs)
