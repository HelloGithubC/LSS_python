"""Resampling workflows, sample reconstruction and covariance statistics.

Spatial selection and cache policy stay here. Corrfunc measurement routines
are provided by tpcf; result construction is provided by xismu. Imported public
counter/helper names remain available for compatibility with existing users.
Optional Jackknife cross-pair corrections are applied during reconstruction.
"""

import numpy as np 
from numba import njit
from .pair_counting import get_neighbors
from .tpcf import (
    compute_DD_JK, compute_DR_JK, compute_RR_JK,
    compute_subsample_pairs, extract_npairs,
)
from .xismu import create_xismu_from_pairs
from tqdm import tqdm
import time
import os
import warnings
import joblib

def run_jaccknife_fftpower(data, boxsize, Nmesh, ngrids, nthreads=1, with_weights=False, with_values=False, dk=None, verbose=True):
    """
    Compute Jackknife power spectrum 2D measurements by leaving out one subbox at a time.

    Parameters
    ----------
    data : ndarray
        Data array with shape (N, 3) for positions only, (N, 4) for positions + weights or values,
        or (N, 5) for positions + weights + values.
    boxsize : float or array-like
        Box size. If float, assumes cubic box.
    ngrids : int or array-like of 3 ints
        Number of divisions along each axis for Jackknife subboxes.
        Total number of Jackknife samples = ngrids[0] * ngrids[1] * ngrids[2].
    Nmesh : int or array-like of 3 ints
        Number of grid cells for the power spectrum mesh. This determines the resolution
        of the FFT mesh used for P(k) calculation.
    nthreads : int, optional
        Number of threads for parallel computation.
    with_weights : bool, optional
        If True, the 4th column of data is treated as weights.
    with_values : bool, optional
        If True, the 4th (or 5th if with_weights also True) column of data is treated as values.
    dk : float, optional
        Bin size for k. If None, uses default.

    Returns
    -------
    list of FFTPower2D
        List of FFTPower2D objects, one for each Jackknife sample (leave-one-out).
    """
    from .mesh import Mesh
    from .fftpower import FFTPower2D

    # Validate data columns
    n_cols = data.shape[1]
    if not with_weights and not with_values:
        if n_cols != 3:
            raise ValueError("data must have 3 columns if with_weights and with_values are False")
    elif (with_weights and not with_values) or (not with_weights and with_values):
        if n_cols != 4:
            raise ValueError("data must have 4 columns if with_weights and with_values are not both False")
    else:  # with_weights and with_values
        if n_cols != 5:
            raise ValueError("data must have 5 columns if with_weights and with_values are both True")

    # Normalize boxsize and ngrids
    if isinstance(boxsize, (int, float)):
        boxsize = np.array([boxsize, boxsize, boxsize])
    if isinstance(ngrids, (int, float)):
        ngrids = np.array([ngrids, ngrids, ngrids], dtype=np.int32)
    else:
        ngrids = np.array(ngrids, dtype=np.int32)

    n_subboxes = int(np.prod(ngrids))

    # The Jackknife split is intentionally non-periodic.  Validate this
    # contract before assigning particles to subboxes so that no particles
    # are silently dropped by get_sub_box_shift.
    positions = data[:, :3]
    invalid_position_rows = np.any(
        ~np.isfinite(positions) | (positions < 0) | (positions > boxsize),
        axis=1,
    )
    if np.any(invalid_position_rows):
        first_invalid = int(np.flatnonzero(invalid_position_rows)[0])
        raise ValueError(
            "All particle positions must lie within [0, BoxSize] for "
            "non-periodic Jackknife subbox assignment. "
            f"First invalid row is {first_invalid}: "
            f"{positions[first_invalid]!r}, BoxSize={boxsize!r}."
        )

    # Divide data into subboxes (keep global coordinates)
    data_subboxes = get_sub_box_shift(
        data, boxsize, ngrids, perodic=False, shift=False
    )

    # Build an ordered list of subbox views.  Keep these views throughout the
    # Jackknife loop instead of stacking the complete catalog for every sample.
    subbox_data_list = []
    for i in range(ngrids[0]):
        for j in range(ngrids[1]):
            for k in range(ngrids[2]):
                subbox_data = data_subboxes[i, j, k]
                subbox_data_list.append(subbox_data)

    # The list above retains the underlying subbox arrays, so the object grid
    # is no longer needed.
    del data_subboxes

    # Compute Jackknife samples: for each subbox, leave it out and compute
    # P(k) directly from the remaining subbox arrays.
    fftpower2d_list = []
    indices = range(n_subboxes)
    if verbose:
        indices = tqdm(indices, total=n_subboxes, desc="Computing Jackknife samples")
    for idx in indices:
        kept_subboxes = [
            subbox for subbox_idx, subbox in enumerate(subbox_data_list)
            if subbox_idx != idx and len(subbox) > 0
        ]
        if not kept_subboxes:
            raise ValueError(f"All data is in one subbox; cannot create Jackknife sample by removing subbox {idx}")

        pos = [subbox[:, :3] for subbox in kept_subboxes]

        # Prepare the fields for each retained subbox without allocating
        # full-catalog mask, weight, or value arrays.
        if with_weights and with_values:
            w = [subbox[:, 3] for subbox in kept_subboxes]
            v = [subbox[:, 4] for subbox in kept_subboxes]
        elif with_weights:
            w = [subbox[:, 3] for subbox in kept_subboxes]
            v = None
        elif with_values:
            w = None
            v = [subbox[:, 3] for subbox in kept_subboxes]
        else:
            w = None
            v = None

        # Create mesh for the full box
        mesh = Mesh(Nmesh, boxsize)
        mesh.to_mesh(pos, values=v, weights=w, nthreads=nthreads, c_api=True, pybind=True)
        # Deposition is complete, so these sample-specific arrays are no longer needed.
        del pos, w, v, kept_subboxes
        mesh.r2c(compensated=True, nthreads=nthreads, c_api=True, pybind=True)
        # FFTPower2D consumes only the complex field.  Releasing the real
        # field reduces the per-sample peak memory footprint.
        mesh.real_field = None

        # Correct the number count: N should equal W (since W_total correctly reflects kept particles)
        mesh.attrs["N"] = int(mesh.attrs["W"])

        # Create FFTPower2D and compute power spectrum
        fftpower_2d = FFTPower2D(Nmesh, boxsize)
        fftpower_2d.attrs["num_per_V"] = mesh.attrs["num_per_V"]
        fftpower_2d.cal_ps_2d_from_mesh(mesh, nthreads=nthreads, dk=dk)

        fftpower2d_list.append(fftpower_2d)
        del mesh

    del subbox_data_list
    return fftpower2d_list
    

def get_sub_box_shift(data, boxsize, ngrids, max_points_default=None, perodic=False, shift=False):
    """
    Divide data into subvolumes.
    
    Parameters
    ----------
    data : ndarray
        Data array with shape (N, 3) or (N, 4).
    boxsize : float or array-like
        Box size.
    ngrids : int or array-like
        Number of divisions along each axis.
    max_points_default : int, optional
        Maximum number of points per subvolume.
    perodic : bool
        Whether to apply periodic boundary conditions.
    shift : bool
        If True, convert global coordinates to local coordinates (subtract subvolume origin).
        If False, keep global coordinates.
    
    Returns
    -------
    data_out_array : ndarray of object
        3D array of subvolume data arrays.
    """
    if isinstance(boxsize, float) or isinstance(boxsize, int):
        boxsize = np.array([boxsize, boxsize, boxsize])
    if isinstance(ngrids, float) or isinstance(ngrids, int):
        ngrids = np.array([ngrids, ngrids, ngrids], dtype=np.int32)
    data_new_array, counts_array = get_sub_box_shift_core(data, boxsize, ngrids, max_points_default, perodic, shift)
    data_out_array = np.empty(shape=ngrids, dtype=object)
    for i in range(ngrids[0]):
        for j in range(ngrids[1]):
            for k in range(ngrids[2]):
                data_out_array[i, j, k] = data_new_array[i, j, k, :counts_array[i, j, k]]
    return data_out_array

@njit
def get_sub_box_shift_core(data, boxsize, ngrids, max_points_default=None, perodic=False, shift=False):
    sub_box_size = boxsize / ngrids
    num = data.shape[0]
    elements_size = data.shape[1]

    if max_points_default is None:
        max_points_default = np.int64(num / np.prod(ngrids) * 2)
    else:
        max_points_default = np.int64(max_points_default)
    data_new_array = np.empty(shape=(ngrids[0], ngrids[1], ngrids[2]) + (max_points_default, elements_size), dtype=data.dtype) 
    counts_array = np.zeros(shape=(ngrids[0], ngrids[1], ngrids[2]), dtype=np.int64)

    for i in range(num):
        x_temp, y_temp, z_temp = data[i, :3]
        if perodic:
            x_temp = x_temp % boxsize[0]
            y_temp = y_temp % boxsize[1]
            z_temp = z_temp % boxsize[2]
        else:
            if x_temp < 0 or x_temp > boxsize[0] or y_temp < 0 or y_temp > boxsize[1] or z_temp < 0 or z_temp > boxsize[2]:
                continue
            if x_temp == boxsize[0]:
                x_temp -= 1e-10 
            if y_temp == boxsize[1]:
                y_temp -= 1e-10
            if z_temp == boxsize[2]:
                z_temp -= 1e-10
        x_i = np.int32(x_temp / sub_box_size[0])
        y_i = np.int32(y_temp / sub_box_size[1])
        z_i = np.int32(z_temp / sub_box_size[2])

        # Only shift coordinates if shift=True
        if shift:
            x_temp -= x_i * sub_box_size[0]
            y_temp -= y_i * sub_box_size[1]
            z_temp -= z_i * sub_box_size[2]

        count_temp = counts_array[x_i, y_i, z_i]
        if count_temp >= max_points_default:
            raise RuntimeError("Too many points in a sub-box (larger than max_points_default)")
        data_new_array[x_i, y_i, z_i, count_temp, :3] = x_temp, y_temp, z_temp
        data_new_array[x_i, y_i, z_i, count_temp, 3:] = data[i, 3:]
        counts_array[x_i, y_i, z_i] += 1

    return data_new_array, counts_array 

def run_jackknife_tpCF(data, random, sedges, mubin, with_weight,
                       boxsize, ngrids, refine_factors=(2, 2, 1), rr_filename=None, force_rr=False, nthreads=1, verbose=False,
                       full_output=False, *, correction=None):
    """
    Main function to compute Jackknife two-point correlation function.
    
    Parameters
    ----------
    data : ndarray
        Complete data array with shape (N, 3) or (N, 4).
        Will be divided into ngrids[0] x ngrids[1] x ngrids[2] subvolumes internally.
    random : ndarray
        Random catalog array with shape (M, 3) or (M, 4).
    sedges : array-like
        Separation bin edges.
    mubin : int
        Number of mu bins.
    with_weight : bool
        If True, use the 4th column of data as weights.
    boxsize : float or array-like
        Box size. If float, assumes cubic box.
    ngrids : int or array-like of 3 ints
        Number of divisions along each axis.
        If int, assumes same number for all axes (ngrids^3 total subvolumes).
    refine_factors : tuple of 3 ints
        (x_refine_factor, y_refine_factor, z_refine_factor) for DDsmu.
    rr_filename : str or None
        Path to save/load RR computation results via joblib.
        If None, compute RR every time.
        If file exists and force_rr=False, load from file.
        If file doesn't exist or force_rr=True, compute and save to file.
    force_rr : bool
        If True, force recompute RR even if file exists.
    nthreads : int
        Number of threads for parallel computation.
    verbose : bool
        Whether to print progress information.
    full_output : bool
        If True, return all intermediate results.
    correction : None or {'mohammad21'}, optional
        None preserves ordinary delete-one reconstruction. 'mohammad21' scales
        incident cross-pair deductions and their normalizations by the factor
        in arXiv:2109.07071, Eq. 27. Raw counts and RR caches are unchanged.
    
    Returns
    -------
    result : dict or ndarray (xismu_jk)
        Dictionary containing (when full_output=False):
        - 'xismu_jk': ndarray of xismu objects (n_cubes,) - xismu for each JK sample
        
        Additional fields (when full_output=True):
        - 'xismu_full': xismu object for full sample
        - 'sedges': separation bin edges
        - 'muedges': mu bin edges
        - 'DD_internal': dict of internal DD results
        - 'DD_cross': dict of cross DD results
        - 'DR_internal': dict of internal DR results (data_i vs random_i)
        - 'DR_cross': dict of cross DR results (data_i vs random_j, j is neighbor of i)
        - 'RR_internal': dict of internal RR results
        - 'RR_cross': dict of cross RR results
        - 'RR_full': RR full result
    """
    return _run_jackknife_tpCF(
        data, random, sedges, mubin, with_weight, boxsize, ngrids,
        refine_factors, rr_filename, force_rr, nthreads, verbose, full_output,
        correction=correction,
    )


def _restore_zero_weight_components(components):
    """Undo the all-zero weight fallback in historical weighted RR maps."""
    return {
        key: np.zeros(value.shape, dtype=np.float64)
        if value is not None and value.dtype.kind in "iu" else value
        for key, value in components.items()
    }


def _run_jackknife_tpCF(data, random, sedges, mubin, with_weight,
                         boxsize, ngrids, refine_factors=(2, 2, 1),
                         rr_filename=None, force_rr=False, nthreads=1,
                         verbose=False, full_output=False, *, pair_counters=None,
                         correction=None):
    """Run the shared workflow with optional distributed counting callbacks."""
    counters = ({"DD": compute_DD_JK, "DR": compute_DR_JK, "RR": compute_RR_JK}
                if pair_counters is None else pair_counters)
    # Robustness: ensure data and random have consistent dtypes
    # Use the higher precision dtype
    if data.dtype != random.dtype:
        # Determine higher precision dtype
        if data.dtype.itemsize > random.dtype.itemsize:
            higher_dtype = data.dtype
            lower_name = 'random'
        else:
            higher_dtype = random.dtype
            lower_name = 'data'
        
        if verbose:
            print(f"Warning: data dtype ({data.dtype}) and random dtype ({random.dtype}) differ. "
                  f"Converting both to higher precision dtype: {higher_dtype}")
        
        data = data.astype(higher_dtype)
        random = random.astype(higher_dtype)
    
    # Robustness: add weight column if with_weight=True but data/random have < 4 columns
    # Preserve original dtype to avoid implicit type promotion
    if with_weight:
        if data.shape[1] < 4:
            if verbose:
                print(f"Warning: with_weight=True but data has {data.shape[1]} columns. "
                      f"Adding weight column with value 1.0 (dtype: {data.dtype})")
            data = np.column_stack([data, np.ones(len(data), dtype=data.dtype)])
        if random.shape[1] < 4:
            if verbose:
                print(f"Warning: with_weight=True but random has {random.shape[1]} columns. "
                      f"Adding weight column with value 1.0 (dtype: {random.dtype})")
            random = np.column_stack([random, np.ones(len(random), dtype=random.dtype)])
    
    # Normalize ngrids to array
    if isinstance(ngrids, int):
        ngrids = np.array([ngrids, ngrids, ngrids], dtype=np.int32)
    elif isinstance(ngrids, (list, tuple)):
        ngrids = np.array(ngrids, dtype=np.int32)
    
    n_cubes = int(np.prod(ngrids))
    alpha = _jackknife_alpha(correction, n_cubes)
    if verbose:
        print(f"Jackknife correction: {correction!r}, cross-deduction alpha={alpha:.12g}", flush=True)
    
    if verbose:
        print(f"Dividing data into {ngrids[0]}x{ngrids[1]}x{ngrids[2]} = {n_cubes} subvolumes...")
    
    # Divide data into subvolumes
    data_array = get_sub_box_shift(data, boxsize, ngrids)
    
    # Divide random into subvolumes (same grid as data)
    random_array = get_sub_box_shift(random, boxsize, ngrids)
    
    # Convert 3D array to list (ordered as [sub(0,0,0), sub(0,0,1), ..., sub(0,1,0), ...])
    data_list = []
    random_list = []
    for i in range(ngrids[0]):
        for j in range(ngrids[1]):
            for k in range(ngrids[2]):
                data_list.append(data_array[i, j, k])
                random_list.append(random_array[i, j, k])
    
    if verbose:
        print(f"Number of subvolumes: {n_cubes} = {ngrids[0]}x{ngrids[1]}x{ngrids[2]}")
    
    # Step 1: Compute RR (internal + cross between neighboring subvolumes)
    # RR is the most time-consuming part, so we put it first and support caching
    RR_internal = None
    RR_cross = None
    RR_full = None
    rr_weighted = with_weight

    # Initialize muedges (will be extracted from RR_full or use default)
    computed_muedges = None

    if rr_filename is not None and os.path.exists(rr_filename) and not force_rr:
        if verbose:
            print(f"Loading RR results from {rr_filename}...")
        RR_full_dict = joblib.load(rr_filename)
        RR_internal = RR_full_dict['RR_internal']
        RR_cross = RR_full_dict['RR_cross']
        RR_full = RR_full_dict['RR_full']
        # Load sedges and muedges from saved file
        saved_sedges = RR_full_dict.get('sedges', None)
        saved_muedges = RR_full_dict.get('muedges', None)
        rr_weighted = RR_full_dict.get('with_weight', with_weight)

        if RR_full_dict.get('with_weight'):
            # Historical weighted caches used integer npairs only when a
            # component's entire weightavg array was zero.
            RR_internal = _restore_zero_weight_components(RR_internal)
            RR_cross = _restore_zero_weight_components(RR_cross)
        
        # Check if parameters match - give warning for with_weight difference, error for others
        if saved_sedges is None or saved_muedges is None:
            raise ValueError("Cached RR file is corrupted: missing sedges or muedges.")
            
        if ((saved_sedges[0] == 0.0) != (sedges[0] == 0.0)
                or len(saved_sedges) != len(sedges) or not np.allclose(saved_sedges, sedges)):
            raise ValueError(f"Cached RR sedges do not match current sedges. "
                           f"Cache file may be from different configuration.")
            
        # Check muedges consistency - compare with default generation from mubin
        expected_muedges = np.linspace(0, 1, mubin + 1)
        if not np.allclose(saved_muedges, expected_muedges):
            raise ValueError(f"Cached RR muedges do not match expected muedges for mubin={mubin}. "
                           f"Cache file may be from different configuration.")
        
        # Only give warning for with_weight difference (RR weight is usually 1 anyway)
        if rr_weighted != with_weight:
            if verbose:
                print(f"Warning: loaded RR was computed with with_weight={rr_weighted}, "
                      f"but current with_weight={with_weight}. Proceeding with cached result.")
        
        computed_muedges = saved_muedges
        sedges = saved_sedges
        
    elif rr_filename is not None and os.path.exists(rr_filename) and force_rr:
        # Force recompute - will overwrite existing cache
        if verbose:
            print(f"Force flag set, recomputing RR and overwriting {rr_filename}...")
        computed_muedges = None
    else:
        # No cache file or force_rr=False but file doesn't exist
        computed_muedges = None
    
    # Only recompute if forced or no valid cache
    if force_rr or computed_muedges is None:
        if verbose:
            if rr_filename is not None and os.path.exists(rr_filename) and force_rr:
                print(f"Force flag set, recomputing RR and saving to {rr_filename}...")
            elif rr_filename is not None:
                print(f"RR file not found, computing RR and saving to {rr_filename}...")
            else:
                print("Computing RR...")
        
        RR_internal, RR_cross, RR_full = counters["RR"](
            random_list, sedges, mubin, with_weight, boxsize,
            refine_factors, nthreads, verbose, ngrids
        )

        # Generate muedges based on mubin (standard linear spacing)
        computed_muedges = np.linspace(0, 1, mubin + 1)

        if rr_filename is not None:
            if verbose:
                print(f"Saving RR results to {rr_filename}...")
            # Save only weighted npairs to reduce storage size
            RR_full_dict = {
                'RR_internal': extract_npairs(RR_internal, with_weight, allow_zero_fallback=False),
                'RR_cross': extract_npairs(RR_cross, with_weight, allow_zero_fallback=False),
                'RR_full': RR_full,
                'sedges': sedges,
                'muedges': computed_muedges,
                'with_weight': with_weight,
            }
            # Ensure directory exists
            os.makedirs(os.path.dirname(rr_filename), exist_ok=True)
            joblib.dump(RR_full_dict, rr_filename)
    
    # Step 2: Compute DD (internal + cross between neighboring subvolumes)
    if verbose:
        print("Computing DD...")
    DD_internal, DD_cross = counters["DD"](
        data_list, sedges, mubin, with_weight, boxsize,
        refine_factors, nthreads, verbose, ngrids
    )
    
    # Step 3: Compute DR (internal + cross between neighboring subvolumes)
    if verbose:
        print("Computing DR...")
    DR_internal, DR_cross = counters["DR"](
        data_list, random_list, sedges, mubin, with_weight, boxsize,
        refine_factors, nthreads, verbose, ngrids
    )
    
    if verbose:
        print("Computing Jackknife correlation functions...")
    
    # Step 4: Compute Jackknife correlation functions
    xi_results = compute_jackknife_xi(
        DD_internal, DD_cross, DR_internal, DR_cross, RR_internal, RR_cross,
        data_list, random_list, sedges, mubin, with_weight,
        muedges=computed_muedges, correction=correction,
        dd_weighted=with_weight, rr_weighted=rr_weighted,
    )
    
    if verbose:
        print("Done!")
    
    if full_output:
        # Return only simplified arrays (weighted npairs) to reduce storage size
        # Keep xismu objects and edges, convert pair counts to simple arrays
        # The arrays about RR have been stored in the cache file, so we can skip them here
        xi_results_filtered = {
            'xismu_jk': xi_results['xismu_jk'],
            'xismu_full': xi_results['xismu_full'],
            'sedges': xi_results['sedges'],
            'muedges': xi_results['muedges'],
            'DD_internal': extract_npairs(DD_internal, with_weight, allow_zero_fallback=False),
            'DD_cross': extract_npairs(DD_cross, with_weight, allow_zero_fallback=False),
            'DR_internal': extract_npairs(DR_internal, with_weight, allow_zero_fallback=False),
            'DR_cross': extract_npairs(DR_cross, with_weight, allow_zero_fallback=False),
        }
        return xi_results_filtered
    else:
        return xi_results['xismu_jk']

def run_subsample_tpCF(data, random, sedges, mubin, with_weight,
                           boxsize, ngrids, refine_factors=(2, 2, 1), 
                           rr_filename=None, force_rr=False, nthreads=1, verbose=False, full_output=False):
    """
    Compute two-point correlation function for each subvolume as independent samples.
    Each subvolume is treated as an independent sample with the same random catalog.
    
    Parameters
    ----------
    data : ndarray
        Complete data array with shape (N, 3) or (N, 4).
        Will be divided into ngrids[0] x ngrids[1] x ngrids[2] subvolumes.
    random : ndarray
        Random catalog array with shape (M, 3) or (M, 4).
        Used as-is for each subvolume (not divided). Represents a single subvolume-sized random catalog.
    sedges : array-like
        Separation bin edges.
    mubin : int
        Number of mu bins.
    with_weight : bool
        If True, use the 4th column of data as weights.
    boxsize : float or array-like
        Total box size. If float, assumes cubic box.
    ngrids : int or array-like of 3 ints
        Number of divisions along each axis.
        If int, assumes same number for all axes (ngrids^3 total subvolumes).
    refine_factors : tuple of 3 ints
        (x_refine_factor, y_refine_factor, z_refine_factor) for DDsmu.
    rr_filename : str or None
        Path to save/load RR computation results via joblib.
        If None, compute RR every time.
        If file exists and force_rr=False, load from file.
        If file doesn't exist or force_rr=True, compute and save to file.
    force_rr : bool
        If True, force recompute RR even if file exists.
    nthreads : int
        Number of threads for parallel computation.
    verbose : bool
        Whether to print progress information.
    full_output : bool
        If True, return full output with DD_sub, DR_sub.
    
    Returns
    -------
    result : dict or ndarray (xismu_sub)
        Dictionary containing:
        - 'xismu_sub': ndarray of xismu objects (n_cubes,) - xismu for each subvolume
        - 'sedges': separation bin edges (if full_output)
        - 'muedges': mu bin edges (if full_output)
        - 'DD_sub': dict of DD results for each subvolume (if full_output)
        - 'DR_sub': dict of DR results for each subvolume (if full_output)
    """
    return _run_subsample_tpCF(
        data, random, sedges, mubin, with_weight, boxsize, ngrids,
        refine_factors, rr_filename, force_rr, nthreads, verbose, full_output,
    )


def _run_subsample_tpCF(data, random, sedges, mubin, with_weight,
                         boxsize, ngrids, refine_factors=(2, 2, 1),
                         rr_filename=None, force_rr=False, nthreads=1,
                         verbose=False, full_output=False, *, pair_counters=None):
    """Run the shared workflow with optional distributed counting callbacks."""
    count_subsamples = (compute_subsample_pairs if pair_counters is None
                        else pair_counters["subsample"])
    # Robustness: ensure data and random have consistent dtypes
    # Use the higher precision dtype
    if data.dtype != random.dtype:
        # Determine higher precision dtype
        if data.dtype.itemsize > random.dtype.itemsize:
            higher_dtype = data.dtype
            lower_name = 'random'
        else:
            higher_dtype = random.dtype
            lower_name = 'data'
        
        if verbose:
            print(f"Warning: data dtype ({data.dtype}) and random dtype ({random.dtype}) differ. "
                  f"Converting both to higher precision dtype: {higher_dtype}")
        
        data = data.astype(higher_dtype)
        random = random.astype(higher_dtype)
    
    # Robustness: add weight column if with_weight=True but data/random have < 4 columns
    # Preserve original dtype to avoid implicit type promotion
    if with_weight:
        if data.shape[1] < 4:
            if verbose:
                print(f"Warning: with_weight=True but data has {data.shape[1]} columns. "
                      f"Adding weight column with value 1.0 (dtype: {data.dtype})")
            data = np.column_stack([data, np.ones(len(data), dtype=data.dtype)])
        if random.shape[1] < 4:
            if verbose:
                print(f"Warning: with_weight=True but random has {random.shape[1]} columns. "
                      f"Adding weight column with value 1.0 (dtype: {random.dtype})")
            random = np.column_stack([random, np.ones(len(random), dtype=random.dtype)])
    
    # Normalize ngrids to array
    if isinstance(ngrids, int):
        ngrids = np.array([ngrids, ngrids, ngrids], dtype=np.int32)
    elif isinstance(ngrids, (list, tuple)):
        ngrids = np.array(ngrids, dtype=np.int32)
    
    # Normalize boxsize to array
    if isinstance(boxsize, (float, int)):
        boxsize = np.array([boxsize, boxsize, boxsize])
    
    n_cubes = int(np.prod(ngrids))
    sub_boxsize = boxsize / ngrids
    
    if verbose:
        print(f"Dividing data into {ngrids[0]}x{ngrids[1]}x{ngrids[2]} = {n_cubes} subvolumes...")
        print(f"Subvolume box size: {sub_boxsize[0]:.2f} x {sub_boxsize[1]:.2f} x {sub_boxsize[2]:.2f}")
    
    # Divide data into subvolumes with shift=True (local coordinates)
    data_array = get_sub_box_shift(data, boxsize, ngrids, shift=True)
    
    # Convert 3D array to list
    data_list = []
    for i in range(ngrids[0]):
        for j in range(ngrids[1]):
            for k in range(ngrids[2]):
                data_list.append(data_array[i, j, k])
    
    # Storage for results
    DD_sub = {}
    DR_sub = {}
    xismu_sub = np.empty(n_cubes, dtype=object)
    
    sbin = len(sedges) - 1
    
    # Compute normalization for RR (same for all subvolumes)
    if with_weight:
        nr = np.sum(random[:, 3])
        sum_wr2 = np.sum(random[:, 3]**2)
    else:
        nr = len(random)
        sum_wr2 = nr
    norm_RR = nr * nr - sum_wr2
    
    # Initialize muedges (will be extracted from RR_result or use default)
    computed_muedges = None
    RR_result = None
    rr_from_cache = False
    rr_weighted = with_weight
    raw_self_pairs = True

    # Try to load RR from cache
    if rr_filename is not None and os.path.exists(rr_filename) and not force_rr:
        if verbose:
            print(f"Loading RR results from {rr_filename}...")
        RR_cache_dict = joblib.load(rr_filename)
        RR_result = RR_cache_dict['RR_result']
        
        # Load sedges and muedges from saved file
        saved_sedges = RR_cache_dict.get('sedges', None)
        saved_muedges = RR_cache_dict.get('muedges', None)
        rr_weighted = RR_cache_dict.get('with_weight', with_weight)
        raw_self_pairs = RR_cache_dict.get('raw_self_pairs', False)
        saved_sub_boxsize = RR_cache_dict.get('sub_boxsize', None)
        
        # Check if parameters match
        if saved_sedges is None or saved_muedges is None:
            raise ValueError("Cached RR file is corrupted: missing sedges or muedges.")
            
        if ((saved_sedges[0] == 0.0) != (sedges[0] == 0.0)
                or len(saved_sedges) != len(sedges) or not np.allclose(saved_sedges, sedges)):
            raise ValueError(f"Cached RR sedges do not match current sedges. "
                           f"Cache file may be from different configuration.")
            
        # Check muedges consistency
        expected_muedges = np.linspace(0, 1, mubin + 1)
        if not np.allclose(saved_muedges, expected_muedges):
            raise ValueError(f"Cached RR muedges do not match expected muedges for mubin={mubin}. "
                           f"Cache file may be from different configuration.")
        
        # Check sub_boxsize consistency
        if saved_sub_boxsize is not None and not np.allclose(saved_sub_boxsize, sub_boxsize):
            raise ValueError(f"Cached RR sub_boxsize does not match current sub_boxsize. "
                           f"Cache file may be from different configuration.")
        
        # Only give warning for with_weight difference
        if rr_weighted != with_weight:
            if verbose:
                print(f"Warning: loaded RR was computed with with_weight={rr_weighted}, "
                      f"but current with_weight={with_weight}. Proceeding with cached result.")

        if not raw_self_pairs and abs(saved_sedges[0]) < 1e-5:
            # Old writers adjusted npairs even for weighted or tiny positive bins.
            if rr_weighted or saved_sedges[0] != 0.0:
                warnings.warn(
                    f"Legacy subsample RR cache {rr_filename} may contain an incorrect "
                    "first bin. Rebuild with force_rr=True before using that bin.",
                    RuntimeWarning, stacklevel=2,
                )
        
        computed_muedges = saved_muedges
        sedges = saved_sedges
        rr_from_cache = True
        
    elif rr_filename is not None and os.path.exists(rr_filename) and force_rr:
        # Force recompute - will overwrite existing cache
        if verbose:
            print(f"Force flag set, recomputing RR and overwriting {rr_filename}...")
        computed_muedges = None
    else:
        # No cache file or force_rr=False but file doesn't exist
        computed_muedges = None
    
    # Only recompute if forced or no valid cache
    if force_rr or not rr_from_cache:
        if verbose:
            if rr_filename is not None and os.path.exists(rr_filename) and force_rr:
                print(f"Force flag set, recomputing RR and saving to {rr_filename}...")
            elif rr_filename is not None:
                print(f"RR file not found, computing RR and saving to {rr_filename}...")
            else:
                print("Computing RR...")
            start_time = time.time()
        
        RR_result = count_subsamples(
            None, random, sedges, mubin, with_weight, sub_boxsize[0],
            refine_factors, nthreads, verbose, run_parts=("RR",),
        )["RR_result"]
        
        # Generate muedges based on mubin
        computed_muedges = np.linspace(0, 1, mubin + 1)
        
        if verbose:
            end_time = time.time()
            print(f"Done! Time elapsed: {end_time - start_time:.2f} seconds")

        if rr_filename is not None:
            if verbose:
                print(f"Saving RR results to {rr_filename}...")
            RR_cache_dict = {
                'RR_result': RR_result,
                'sedges': sedges,
                'muedges': computed_muedges,
                'with_weight': with_weight,
                'sub_boxsize': sub_boxsize,
                'raw_self_pairs': True,
            }
            # Ensure directory exists
            os.makedirs(os.path.dirname(rr_filename), exist_ok=True)
            joblib.dump(RR_cache_dict, rr_filename)

    # Extract RR pair counts (same for all subvolumes)
    RR = extract_npairs(RR_result, rr_weighted, allow_zero_fallback=False).reshape(sbin, mubin)
    if raw_self_pairs and not rr_weighted and sedges[0] == 0.0:
        RR = _without_self_pairs(RR, len(random))

    # Get mu edges
    mumax_str = "mumax" if "mumax" in RR_result.dtype.names else "mu_max"
    muedges = np.append([0], RR_result[mumax_str].reshape(sbin, mubin)[0])
    
    # Count prepared subvolumes before constructing their statistical results.
    sub_pairs = count_subsamples(
        data_list, random, sedges, mubin, with_weight, sub_boxsize[0],
        refine_factors, nthreads, verbose, run_parts=("DD", "DR"),
    )
    DD_sub, DR_sub = sub_pairs["DD_sub"], sub_pairs["DR_sub"]
    for idx, data_sub in enumerate(data_list):
        if data_sub is None or len(data_sub) < 2:
            DD_sub[idx] = None
            DR_sub[idx] = None
            xismu_sub[idx] = None
            continue
        
        DD_result = DD_sub[idx]
        DR_result = DR_sub[idx]
        
        # Extract pair counts
        DD = _internal_pairs(DD_result, data_sub, sedges, (sbin, mubin), with_weight)
        DR = extract_npairs(DR_result, with_weight, allow_zero_fallback=False).reshape(sbin, mubin)
        
        # Compute normalization factors
        if with_weight:
            nd = np.sum(data_sub[:, 3])
            sum_wd2 = np.sum(data_sub[:, 3]**2)
        else:
            nd = len(data_sub)
            sum_wd2 = nd
        
        norm_DD = nd * nd - sum_wd2
        norm_DR = nd * nr
        
        # Create xismu object
        xismu_sub[idx] = create_xismu_from_pairs(
            DD, DR, RR, norm_DD, norm_DR, norm_RR, sedges, muedges
        )
    
    if verbose:
        print("Done!")
    
    if full_output:
        return {
            'xismu_sub': xismu_sub,
            'sedges': sedges,
            'muedges': muedges,
            'DD_sub': DD_sub,
            'DR_sub': DR_sub,
        }
    else:
        return xismu_sub


def check_and_shift_data(data_list, boxsize, n, index_list=None):
    """
    Check if data points are in correct subvolume positions.
    If not, shift them to the correct position based on the provided index_list.
    
    Parameters
    ----------
    data_list : list of ndarray
        List of subvolume data arrays. Each array has shape (N, 3) or (N, 4).
    boxsize : float
        Total box size.
    n : int
        Number of divisions along each axis (n^3 total subvolumes).
    index_list : list of tuple, optional
        List of (ix, iy, iz) indices for each data in data_list.
        If provided, use these indices to determine the correct position.
        If None, assume data_list is ordered as [sub_000, sub_001, ..., sub_00n-1, sub_010, ...].
    
    Returns
    -------
    data_list_shifted : list of ndarray
        Data list with coordinates shifted to correct positions if needed.
    """
    sub_size = boxsize / n
    data_list_shifted = []
    
    for idx, data in enumerate(data_list):
        if data is None or len(data) == 0:
            data_list_shifted.append(data)
            continue
        
        # Get subvolume indices from index_list or compute from idx
        if index_list is not None:
            ix, iy, iz = index_list[idx]
        else:
            ix = idx // (n * n)
            iy = (idx // n) % n
            iz = idx % n
        
        # Expected coordinate range
        x_min, x_max = ix * sub_size, (ix + 1) * sub_size
        y_min, y_max = iy * sub_size, (iy + 1) * sub_size
        z_min, z_max = iz * sub_size, (iz + 1) * sub_size
        
        # Check if data is already in correct position
        x_in_range = np.all((data[:, 0] >= x_min) & (data[:, 0] < x_max))
        y_in_range = np.all((data[:, 1] >= y_min) & (data[:, 1] < y_max))
        z_in_range = np.all((data[:, 2] >= z_min) & (data[:, 2] < z_max))
        
        if x_in_range and y_in_range and z_in_range:
            data_list_shifted.append(data)
        else:
            # Shift data to correct position using index-based offset
            data_shifted = data.copy()
            shift_x = ix * sub_size
            shift_y = iy * sub_size
            shift_z = iz * sub_size
            
            data_shifted[:, 0] += shift_x
            data_shifted[:, 1] += shift_y
            data_shifted[:, 2] += shift_z
            
            data_list_shifted.append(data_shifted)
    
    return data_list_shifted


def _without_self_pairs(counts, size):
    """Remove native Corrfunc self-pairs from a copy of the zero-bin counts."""
    if counts[0, 0] < size:
        raise ValueError("Autocorrelation zero bin has fewer raw pairs than catalog objects")
    corrected = counts.copy()
    corrected[0, 0] = int(counts[0, 0]) - size
    return corrected


def _internal_pairs(value, catalog, sedges, shape, weighted):
    """Extract native internal counts for an estimator, excluding self-pairs."""
    counts = extract_npairs(value, weighted, allow_zero_fallback=False).reshape(shape)
    if catalog is not None and not weighted and sedges[0] == 0.0:
        return _without_self_pairs(counts, len(catalog))
    return counts


def compute_total_pairs_and_norm(DD_internal=None, DD_cross=None, DR_internal=None, DR_cross=None,
                                 RR_internal=None, RR_cross=None,
                                 data_list=None, random_list=None, sedges=None, mubin=None, 
                                 with_weight=False, muedges=None, *,
                                 dd_weighted=None, rr_weighted=None):
    """
    Compute total pair counts and normalization factors for full sample.
    Inputs may be raw structured histograms or previously extracted arrays.
    
    Parameters
    ----------
    DD_internal : dict or ndarray, optional
        DD results for internal pairs (already processed by extract_npairs).
        If dict: mapping subvolume index to weighted pair counts.
        If ndarray: weighted pair counts array (sbin, mubin).
    DD_cross : dict or ndarray, optional  
        DD results for cross-pairs (already processed by extract_npairs).
    DR_internal : dict or ndarray, optional
        DR results for same-position pairs (already processed by extract_npairs).
    DR_cross : dict or ndarray, optional
        DR results for cross-pairs (already processed by extract_npairs).
    RR_internal : dict or ndarray, optional
        RR results for internal pairs (already processed by extract_npairs).
    RR_cross : dict or ndarray, optional
        RR results for cross-pairs (already processed by extract_npairs).
    data_list : list of ndarray, optional
        List of subvolume data arrays. Required for normalization computation.
    random_list : list of ndarray, optional
        List of subvolume random arrays. Required for normalization computation.
    sedges : array-like, optional
        Separation bin edges. Required for sbin.
    mubin : int, optional
        Number of mu bins. Required for pair computation.
    with_weight : bool
        Whether to use weights.
    muedges : array-like, optional
        Mu bin edges. Will be returned if provided.
    dd_weighted, rr_weighted : bool, optional
        Weight mode used to count each autocorrelation. Defaults to with_weight.
        For per-region internal maps, use the corresponding catalog list to
        remove unweighted self-pairs. Aggregate arrays are taken as supplied.
    
    Returns
    -------
    result : dict
        Dictionary with keys:
        - 'DD_total': ndarray - total DD pair counts (sbin, mubin)
        - 'DR_total': ndarray - total DR pair counts (sbin, mubin) 
        - 'RR_total': ndarray - total RR pair counts (sbin, mubin)
        - 'norm_DD': float - DD normalization factor (requires data_list)
        - 'norm_DR': float - DR normalization factor (requires data_list and random_list)
        - 'norm_RR': float - RR normalization factor (requires random_list)
        - 'data_weight': float - total data weight/count
        - 'random_weight': float - total random weight/count
        - 'data_weight_sq': float - sum of squared data weights
        - 'random_weight_sq': float - sum of squared random weights
        - 'muedges': array-like - mu bin edges (if provided)
        
    Raises
    ------
    ValueError
        If none of DD_internal/DD_cross, DR_internal/DR_cross, RR_internal/RR_cross are provided.
        If sedges or mubin is None when pair computation is requested.
    """
    # Determine sbin
    sbin = len(sedges) - 1 if sedges is not None else None
    
    if sbin is None and (DD_internal is not None or DD_cross is not None or 
                         DR_internal is not None or DR_cross is not None or
                         RR_internal is not None or RR_cross is not None):
        raise ValueError("sedges must be provided when computing pair totals")
    
    if mubin is None and (DD_internal is not None or DD_cross is not None or 
                          DR_internal is not None or DR_cross is not None or
                          RR_internal is not None or RR_cross is not None):
        raise ValueError("mubin must be provided when computing pair totals")
    
    # Check input availability and issue warnings
    dd_inputs_provided = DD_internal is not None or DD_cross is not None
    dr_inputs_provided = DR_internal is not None or DR_cross is not None
    rr_inputs_provided = RR_internal is not None or RR_cross is not None
    
    if not (dd_inputs_provided or dr_inputs_provided or rr_inputs_provided):
        raise ValueError("At least one pair of inputs (DD_internal/DD_cross, DR_internal/DR_cross, RR_internal/RR_cross) must be provided")
    
    if dd_inputs_provided and not (dr_inputs_provided and rr_inputs_provided):
        warnings.warn("Only DD_internal and/or DD_cross provided. DR and RR inputs are missing.")
    elif dr_inputs_provided and not (dd_inputs_provided and rr_inputs_provided):
        warnings.warn("Only DR_internal and/or DR_cross provided. DD and RR inputs are missing.")
    elif rr_inputs_provided and not (dd_inputs_provided and dr_inputs_provided):
        warnings.warn("Only RR_internal and/or RR_cross provided. DD and DR inputs are missing.")
    elif (dd_inputs_provided ^ dr_inputs_provided) or (dd_inputs_provided ^ rr_inputs_provided) or (dr_inputs_provided ^ rr_inputs_provided):
        # XOR condition - partial inputs
        warnings.warn("Partial inputs detected. Some pair types are missing.")
    
    result = {
        'DD_total': None,
        'DR_total': None, 
        'RR_total': None,
        'norm_DD': None,
        'norm_DR': None,
        'norm_RR': None,
        'data_weight': None,
        'random_weight': None,
        'data_weight_sq': None,
        'random_weight_sq': None,
        'muedges': muedges
    }
    
    dd_weighted = with_weight if dd_weighted is None else dd_weighted
    rr_weighted = with_weight if rr_weighted is None else rr_weighted
    shape = (sbin, mubin)
    for name, internal, cross, catalogs, weighted in (
        ('DD', DD_internal, DD_cross, data_list, dd_weighted),
        ('DR', DR_internal, DR_cross, None, with_weight),
        ('RR', RR_internal, RR_cross, random_list, rr_weighted),
    ):
        if internal is None and cross is None:
            continue
        total = np.zeros(shape)
        if isinstance(internal, dict):
            for idx, value in internal.items():
                if value is not None:
                    catalog = catalogs[idx] if catalogs is not None and idx < len(catalogs) else None
                    total += _internal_pairs(value, catalog, sedges, shape, weighted)
        elif internal is not None:
            total += extract_npairs(internal, weighted, allow_zero_fallback=False).reshape(shape)
        cross_values = cross.values() if isinstance(cross, dict) else (cross,)
        for value in cross_values:
            if value is not None:
                total += extract_npairs(value, weighted, allow_zero_fallback=False).reshape(shape)
        result[f'{name}_total'] = total
    
    # Compute normalization factors and weights
    if data_list is not None:
        if with_weight:
            result['data_weight'] = sum(np.sum(d[:, 3]) for d in data_list if d is not None and len(d) > 0)
            result['data_weight_sq'] = sum(np.sum(d[:, 3]**2) for d in data_list if d is not None and len(d) > 0)
        else:
            result['data_weight'] = sum(len(d) for d in data_list if d is not None)
            result['data_weight_sq'] = result['data_weight']
        
        # norm_DD = N_d * N_d - sum(w_d^2)
        result['norm_DD'] = result['data_weight'] * result['data_weight'] - result['data_weight_sq']
    
    if random_list is not None:
        if with_weight:
            result['random_weight'] = sum(np.sum(r[:, 3]) for r in random_list if r is not None and len(r) > 0)
            result['random_weight_sq'] = sum(np.sum(r[:, 3]**2) for r in random_list if r is not None and len(r) > 0)
        else:
            result['random_weight'] = sum(len(r) for r in random_list if r is not None)
            result['random_weight_sq'] = result['random_weight']
        
        # norm_RR = N_r * N_r - sum(w_r^2)
        result['norm_RR'] = result['random_weight'] * result['random_weight'] - result['random_weight_sq']
    
    # norm_DR = N_d * N_r
    if result['data_weight'] is not None and result['random_weight'] is not None:
        result['norm_DR'] = result['data_weight'] * result['random_weight']
    
    return result


def _jackknife_alpha(correction, nregions):
    """Resolve Eq. 27's cross-deduction factor using the TOTAL region count."""
    if correction is None:
        return 1.0
    if not isinstance(correction, str) or correction != 'mohammad21':
        raise ValueError("correction must be None or 'mohammad21'")
    if nregions is None or nregions < 3:
        raise ValueError("'mohammad21' requires at least three Jackknife regions")
    return nregions / (2.0 + np.sqrt(2.0) * (nregions - 1))


def compute_jackknife_deductions(jk_idx, DD_internal=None, DD_cross=None, DR_internal=None, DR_cross=None,
                                RR_internal=None, RR_cross=None, data_list=None, random_list=None,
                                sedges=None, mubin=None, with_weight=False, ngrids_1d=None,
                                *, correction=None, dd_weighted=None, rr_weighted=None):
    """
    Compute deductions (pairs and normalization) for excluding a subvolume.
    Returns what needs to be subtracted from totals.
    
    Parameters
    ----------
    jk_idx : int
        Index of subvolume to exclude.
    DD_internal : dict, optional
        DD results for internal pairs (already processed by extract_npairs).
    DD_cross : dict, optional
        DD results for cross pairs (already processed by extract_npairs).
    DR_internal : dict, optional
        DR results for internal pairs (already processed by extract_npairs).
    DR_cross : dict, optional
        DR results for cross pairs (already processed by extract_npairs).
    RR_internal : dict, optional
        RR results for internal pairs (already processed by extract_npairs).
    RR_cross : dict, optional
        RR results for cross pairs (already processed by extract_npairs).
    data_list : list of ndarray, optional
        Data subvolume lists.
    random_list : list of ndarray, optional
        Random subvolume lists.
    sedges : array-like, optional
        Separation bin edges.
    mubin : int, optional
        Number of mu bins.
    with_weight : bool
        Whether to use weights.
    ngrids_1d : int, optional
        Number of divisions along one axis.
    dd_weighted, rr_weighted : bool, optional
        Weight mode used to count each autocorrelation. Defaults to with_weight.
    correction : None or {'mohammad21'}, optional
        Scale cross deductions only; internal deductions and excluded catalog
        moments retain their original meanings. The total number of regions is
        obtained from a catalog list, or ngrids_1d**3 when lists are absent.
    
    Returns
    -------
    result : dict
        Dictionary with keys (values are None if insufficient data):
        - 'DD_deduct': ndarray - DD pairs to deduct (sbin, mubin)
        - 'DR_deduct': ndarray - DR pairs to deduct (sbin, mubin)
        - 'RR_deduct': ndarray - RR pairs to deduct (sbin, mubin)
        - 'excluded_data_weight': float - excluded data weight/count
        - 'excluded_random_weight': float - excluded random weight/count
        - 'excluded_data_weight_sq': float - sum of squared data weights (for norm_DD)
        - 'excluded_random_weight_sq': float - sum of squared random weights (for norm_RR)
        
    Raises
    ------
    ValueError
        If sedges or mubin is None when pair computation is requested.
        If none of DD_internal/DD_cross, DR_internal/DR_cross, RR_internal/RR_cross are provided.
    """
    nregions = (len(data_list) if data_list is not None else
                len(random_list) if random_list is not None else
                ngrids_1d ** 3 if ngrids_1d is not None else None)
    alpha = _jackknife_alpha(correction, nregions)

    dd_weighted = with_weight if dd_weighted is None else dd_weighted
    rr_weighted = with_weight if rr_weighted is None else rr_weighted

    def cross_contribution(value, weighted):
        counts = extract_npairs(value, weighted, allow_zero_fallback=False).reshape(sbin, mubin)
        return counts if alpha == 1.0 else alpha * counts
    
    sbin = len(sedges) - 1 if sedges is not None else None
    
    result = {
        'DD_deduct': None,
        'DR_deduct': None,
        'RR_deduct': None,
        'excluded_data_weight': None,
        'excluded_random_weight': None,
        'excluded_data_weight_sq': None,
        'excluded_random_weight_sq': None
    }
    
    # Check input availability
    dd_inputs_provided = DD_internal is not None or DD_cross is not None
    dr_inputs_provided = DR_internal is not None or DR_cross is not None
    rr_inputs_provided = RR_internal is not None or RR_cross is not None
    
    if not (dd_inputs_provided or dr_inputs_provided or rr_inputs_provided):
        raise ValueError("At least one pair of inputs (DD_internal/DD_cross, DR_internal/DR_cross, RR_internal/RR_cross) must be provided")
    
    # Check sbin and mubin for pair computation
    if (dd_inputs_provided or dr_inputs_provided or rr_inputs_provided) and (sbin is None or mubin is None):
        raise ValueError("sedges and mubin must be provided when computing pair deductions")
    
    # Issue warnings for partial inputs
    if dd_inputs_provided and not (dr_inputs_provided and rr_inputs_provided):
        warnings.warn("Only DD_internal and/or DD_cross provided. DR and RR inputs are missing.")
    elif dr_inputs_provided and not (dd_inputs_provided and rr_inputs_provided):
        warnings.warn("Only DR_internal and/or DR_cross provided. DD and RR inputs are missing.")
    elif rr_inputs_provided and not (dd_inputs_provided and dr_inputs_provided):
        warnings.warn("Only RR_internal and/or RR_cross provided. DD and DR inputs are missing.")
    elif (dd_inputs_provided ^ dr_inputs_provided) or (dd_inputs_provided ^ rr_inputs_provided) or (dr_inputs_provided ^ rr_inputs_provided):
        # XOR condition - partial inputs
        warnings.warn("Partial inputs detected. Some pair types are missing.")
    
    # Check ngrids_1d for cross-pair computation
    if ngrids_1d is None and (DD_cross is not None or DR_cross is not None or RR_cross is not None):
        warnings.warn("ngrids_1d is None but cross-pair inputs are provided. Cross-pair deductions will be skipped.")
        
    # Compute DD deduction
    if dd_inputs_provided:
        DD_deduct = np.zeros((sbin, mubin))
        
        # Internal DD of excluded subvolume
        if DD_internal is not None and jk_idx in DD_internal:
            if DD_internal[jk_idx] is not None:
                catalog = data_list[jk_idx] if data_list is not None and jk_idx < len(data_list) else None
                DD_deduct += _internal_pairs(DD_internal[jk_idx], catalog, sedges, (sbin, mubin), dd_weighted)
        
        # Cross DD with neighbors
        if DD_cross is not None and ngrids_1d is not None:
            neighbors = get_neighbors(jk_idx, ngrids_1d)
            for neighbor_idx in neighbors:
                pair = (min(jk_idx, neighbor_idx), max(jk_idx, neighbor_idx))
                if pair in DD_cross and DD_cross[pair] is not None:
                    DD_deduct += cross_contribution(DD_cross[pair], dd_weighted)
                    
        result['DD_deduct'] = DD_deduct
    
    # Compute DR deduction
    if dr_inputs_provided:
        DR_deduct = np.zeros((sbin, mubin))
        
        # Internal DR of excluded subvolume
        if DR_internal is not None and jk_idx in DR_internal:
            if DR_internal[jk_idx] is not None:
                DR_deduct += extract_npairs(
                    DR_internal[jk_idx], with_weight, allow_zero_fallback=False,
                ).reshape(sbin, mubin)
        
        # Cross DR with neighbors (both directions)
        if DR_cross is not None and ngrids_1d is not None:
            neighbors = get_neighbors(jk_idx, ngrids_1d)
            for neighbor_idx in neighbors:
                # Direction 1: (jk_idx, neighbor_idx)
                pair_ij = (jk_idx, neighbor_idx)
                if pair_ij in DR_cross and DR_cross[pair_ij] is not None:
                    DR_deduct += cross_contribution(DR_cross[pair_ij], with_weight)
                
                # Direction 2: (neighbor_idx, jk_idx)
                pair_ji = (neighbor_idx, jk_idx)
                if pair_ji in DR_cross and DR_cross[pair_ji] is not None:
                    DR_deduct += cross_contribution(DR_cross[pair_ji], with_weight)
                    
        result['DR_deduct'] = DR_deduct
    
    # Compute RR deduction
    if rr_inputs_provided:
        RR_deduct = np.zeros((sbin, mubin))
        
        # Internal RR of excluded subvolume
        if RR_internal is not None and jk_idx in RR_internal:
            if RR_internal[jk_idx] is not None:
                catalog = random_list[jk_idx] if random_list is not None and jk_idx < len(random_list) else None
                RR_deduct += _internal_pairs(RR_internal[jk_idx], catalog, sedges, (sbin, mubin), rr_weighted)
        
        # Cross RR with neighbors
        if RR_cross is not None and ngrids_1d is not None:
            neighbors = get_neighbors(jk_idx, ngrids_1d)
            for neighbor_idx in neighbors:
                pair = (min(jk_idx, neighbor_idx), max(jk_idx, neighbor_idx))
                if pair in RR_cross and RR_cross[pair] is not None:
                    RR_deduct += cross_contribution(RR_cross[pair], rr_weighted)
                    
        result['RR_deduct'] = RR_deduct
    
    # Compute excluded weights (for external normalization computation)
    if data_list is not None and jk_idx < len(data_list):
        if data_list[jk_idx] is not None and len(data_list[jk_idx]) > 0:
            if with_weight:
                result['excluded_data_weight'] = np.sum(data_list[jk_idx][:, 3])
                result['excluded_data_weight_sq'] = np.sum(data_list[jk_idx][:, 3]**2)
            else:
                result['excluded_data_weight'] = len(data_list[jk_idx])
                result['excluded_data_weight_sq'] = len(data_list[jk_idx])
        else:
            result['excluded_data_weight'] = 0
            result['excluded_data_weight_sq'] = 0
    else:
        if data_list is not None:
            warnings.warn(f"jk_idx {jk_idx} is out of range for data_list (length {len(data_list)})")
    
    if random_list is not None and jk_idx < len(random_list):
        if random_list[jk_idx] is not None and len(random_list[jk_idx]) > 0:
            if with_weight:
                result['excluded_random_weight'] = np.sum(random_list[jk_idx][:, 3])
                result['excluded_random_weight_sq'] = np.sum(random_list[jk_idx][:, 3]**2)
            else:
                result['excluded_random_weight'] = len(random_list[jk_idx])
                result['excluded_random_weight_sq'] = len(random_list[jk_idx])
        else:
            result['excluded_random_weight'] = 0
            result['excluded_random_weight_sq'] = 0
    else:
        if random_list is not None:
            warnings.warn(f"jk_idx {jk_idx} is out of range for random_list (length {len(random_list)})")
    
    return result


def compute_jackknife_xi(DD_internal, DD_cross, DR_internal, DR_cross, RR_internal, RR_cross,
                         data_list, random_list, sedges, mubin, with_weight, muedges=None,
                         *, correction=None, dd_weighted=None, rr_weighted=None):
    """
    Compute two-point correlation function for each Jackknife sample.
    
    Parameters
    ----------
    DD_internal : dict
        DD results for internal pairs of each subvolume.
    DD_cross : dict
        DD results for cross-pairs between neighboring subvolumes.
    DR_internal : dict
        DR results for same-position pairs (data_i vs random_i).
    DR_cross : dict
        DR results for cross-pairs between neighboring subvolumes (data_i vs random_j).
        Each value can be a structured array or a simplified ndarray (weighted npairs).
    RR_internal : dict
        RR results for internal pairs of each subvolume.
        Each value can be a structured array or a simplified ndarray.
    RR_cross : dict
        RR results for cross-pairs between neighboring subvolumes.
        Each value can be a structured array or a simplified ndarray.
    data_list : list of ndarray
        List of n^3 subvolume data arrays.
    random_list : list of ndarray
        List of n^3 subvolume random arrays.
    sedges : array-like
        Separation bin edges.
    mubin : int
        Number of mu bins.
    with_weight : bool
        Whether to use weights.
    muedges : array-like, optional
        Mu bin edges. If None, will use default linear spacing from 0 to 1.
    dd_weighted, rr_weighted : bool, optional
        Weight mode used to count each autocorrelation. Defaults to with_weight.
    correction : None or {'mohammad21'}, optional
        Use ordinary delete-one samples by default. 'mohammad21' removes all
        internal pairs and alpha times incident cross pairs, with matching
        full-catalog pair normalization. The full-sample result is unchanged.
    
    Returns
    -------
    xi_results : dict
        Dictionary with:
        - 'xismu_jk': ndarray of xismu objects (n_cubes,) - xismu for each JK sample
        - 'xismu_full': xismu object for full sample
        - 'sedges': separation bin edges
        - 'muedges': mu bin edges
        - 'DD_internal': dict of internal DD results
        - 'DD_cross': dict of cross DD results
        - 'DR_internal': dict of internal DR results
        - 'DR_cross': dict of cross DR results
        - 'RR_internal': dict of internal RR results
        - 'RR_cross': dict of cross RR results
    """
    n_cubes = len(data_list)
    ngrids_1d = round(n_cubes ** (1/3))
    alpha = _jackknife_alpha(correction, n_cubes)
    
    # Compute total pairs and normalization factors
    total_result = compute_total_pairs_and_norm(
        DD_internal, DD_cross, DR_internal, DR_cross, RR_internal, RR_cross,
        data_list, random_list, sedges, mubin, with_weight, muedges,
        dd_weighted=dd_weighted, rr_weighted=rr_weighted,
    )
    
    # Check if we have sufficient data
    if any(v is None for v in [total_result['DD_total'], total_result['DR_total'], total_result['RR_total'], 
                             total_result['norm_DD'], total_result['norm_DR'], total_result['norm_RR']]):
        # Return empty results
        xismu_jk = np.empty(n_cubes, dtype=object)
        for i in range(n_cubes):
            xismu_jk[i] = None
        xismu_full = None
        return {
            'xismu_jk': xismu_jk,
            'xismu_full': xismu_full,
            'sedges': sedges,
            'muedges': total_result['muedges'],
            'DD_internal': DD_internal,
            'DD_cross': DD_cross,
            'DR_internal': DR_internal,
            'DR_cross': DR_cross,
            'RR_internal': RR_internal,
            'RR_cross': RR_cross,
        }
    
    # Create xismu for full sample
    xismu_full = create_xismu_from_pairs(
        total_result['DD_total'], total_result['DR_total'], total_result['RR_total'],
        total_result['norm_DD'], total_result['norm_DR'], total_result['norm_RR'],
        sedges, total_result['muedges']
    )
    
    # Extract total weights for convenience
    total_data_weight = total_result['data_weight']
    total_random_weight = total_result['random_weight']
    total_data_weight_sq = total_result['data_weight_sq']
    total_random_weight_sq = total_result['random_weight_sq']
    
    # Jackknife samples
    xismu_jk = np.empty(n_cubes, dtype=object)
    
    for jk_idx in range(n_cubes):
        # Compute deductions for this Jackknife sample
        deductions = compute_jackknife_deductions(
            jk_idx, DD_internal, DD_cross, DR_internal, DR_cross,
            RR_internal, RR_cross, data_list, random_list,
            sedges, mubin, with_weight, ngrids_1d, correction=correction,
            dd_weighted=dd_weighted, rr_weighted=rr_weighted,
        )
        
        # Compute Jackknife sample pairs by applying deductions
        DD_jk = None
        if total_result['DD_total'] is not None and deductions['DD_deduct'] is not None:
            DD_jk = total_result['DD_total'].copy() - deductions['DD_deduct']
        
        DR_jk = None
        if total_result['DR_total'] is not None and deductions['DR_deduct'] is not None:
            DR_jk = total_result['DR_total'].copy() - deductions['DR_deduct']
            
        RR_jk = None
        if total_result['RR_total'] is not None and deductions['RR_deduct'] is not None:
            RR_jk = total_result['RR_total'].copy() - deductions['RR_deduct']
        
        # Compute Jackknife sample normalizations
        # Jackknife weights
        jk_data_weight = total_data_weight - deductions['excluded_data_weight']
        jk_random_weight = total_random_weight - deductions['excluded_random_weight']
        jk_data_weight_sq = total_data_weight_sq - deductions['excluded_data_weight_sq']
        jk_random_weight_sq = total_random_weight_sq - deductions['excluded_random_weight_sq']
        
        # norm_DD_jk = N_d_jk * N_d_jk - sum(w_d_jk^2)
        norm_DD_jk = jk_data_weight * jk_data_weight - jk_data_weight_sq
        
        # norm_DR_jk = N_d_jk * N_r_jk
        norm_DR_jk = jk_data_weight * jk_random_weight
        
        # norm_RR_jk = N_r_jk * N_r_jk - sum(w_r_jk^2)
        norm_RR_jk = jk_random_weight * jk_random_weight - jk_random_weight_sq

        if alpha != 1.0:
            # Norms include all possible catalog pairs, including non-neighbor
            # regions. Restore exactly the retained incident cross-pair mass.
            retained = 1.0 - alpha
            excluded_data = deductions['excluded_data_weight']
            excluded_random = deductions['excluded_random_weight']
            norm_DD_jk += retained * 2.0 * excluded_data * jk_data_weight
            norm_DR_jk += retained * (excluded_data * jk_random_weight
                                      + excluded_random * jk_data_weight)
            norm_RR_jk += retained * 2.0 * excluded_random * jk_random_weight
        
        # Create xismu for this JK sample if we have valid results
        if all(v is not None for v in [DD_jk, DR_jk, RR_jk, norm_DD_jk, norm_DR_jk, norm_RR_jk]):
            xismu_jk[jk_idx] = create_xismu_from_pairs(
                DD_jk, DR_jk, RR_jk, norm_DD_jk, norm_DR_jk, norm_RR_jk,
                sedges, total_result['muedges']
            )
        else:
            xismu_jk[jk_idx] = None
    
    return {
        'xismu_jk': xismu_jk,
        'xismu_full': xismu_full,
        'sedges': sedges,
        'muedges': total_result['muedges'],
        'DD_internal': DD_internal,
        'DD_cross': DD_cross,
        'DR_internal': DR_internal,
        'DR_cross': DR_cross,
        'RR_internal': RR_internal,
        'RR_cross': RR_cross,
    }

def get_cov_factor(array, cov_type="normal", use_Hartlab=False, volume_factor=1.0):
    """Compute the total covariance correction factor.

    Combines the base correction factor for the given ``cov_type`` with an
    optional Hartlab correction and a volume scaling factor.

    Parameters
    ----------
    array : ndarray
        Input array with shape (n_samples, n_features) or (n_samples,).
    cov_type : str, optional
        The type of covariance, support "normal", "jk" and "subsample",
        by default "normal".
    use_Hartlab : bool, optional
        Whether to apply Hartlab correction for biased estimation,
        only applicable for "subsample" and "jk" types, by default False.
    volume_factor : float, optional
        Additional multiplicative scaling factor, by default 1.0.

    Returns
    -------
    float
        The total correction factor to multiply the raw covariance by.
    """
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    n_samples, n_features = array.shape

    if cov_type == "jk":
        factor = (n_samples - 1) ** 2 / n_samples
    elif cov_type == "subsample":
        factor = 1.0 / n_samples
    elif cov_type == "normal":
        factor = 1.0
    else:
        raise ValueError(f"Unknown cov_type: {cov_type}")

    if use_Hartlab:
        factor *= (n_samples - 1) / (n_samples - n_features - 2)

    return factor * volume_factor


def get_cov_matrix(
    array,
    cov_type="normal",
    need_slice=slice(None, None, None),
    use_Hartlab=False,
    volume_factor=1.0,
    symmetrize=True,
):
    """ To get the covariance matrix of specific array
    
    Parameters
    ----------
    array : ndarray
        Input array with shape (n_samples, n_features) or (n_samples,)
    cov_type : str, optional
        The type of covariance matrix, support "normal", "jk" and "subsample", by default "normal"
    use_Hartlab : bool, optional
        Whether to apply Hartlab correction for biased estimation,
        only applicable for "subsample" and "jk" types, by default False
    symmetrize : bool, optional
        Whether to explicitly symmetrize the covariance matrix as
        ``0.5 * (cov + cov.T)`` before returning it, by default True.
    
    Returns
    -------
    ndarray
        The covariance matrix after covariance correction
    """
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    elif array.ndim != 2:
        raise ValueError(f"Input array must be 2D, but got {array.ndim}D")

    array = array[:, need_slice]
    
    if cov_type == "normal":
        # Standard sample covariance (unbiased, divides by N-1)
        cov = np.cov(array, rowvar=False, bias=False)
        
    elif cov_type == "subsample":
        # Subsample covariance from run_subsample_tpCF
        # Each subbox is an independent estimate of the full box statistics
        # The samples (n_samples) correspond to the number of subboxes, which 
        # represents the volume ratio between full box and subbox.
        # 
        # Standard covariance estimate from np.cov gives:
        # cov_np = 1/(N-1) * sum((xi - x_mean)^2)
        # 
        # To estimate full box covariance from subbox measurements:
        # cov_full = cov_sub / n_samples (volume correction)
        cov = np.cov(array, rowvar=False, bias=False)
        
    elif cov_type == "jk":
        # Jackknife covariance from run_jackknife_tpCF
        # 
        # Standard Jackknife covariance formula:
        # cov_jk = (N-1)/N * sum((xi - x_mean)^2)
        # 
        # But np.cov with bias=False gives:
        # cov_np = 1/(N-1) * sum((xi - x_mean)^2)
        # 
        # So the conversion factor is:
        # cov_jk = (N-1)/N * (N-1) * cov_np = (N-1)^2 / N * cov_np
        cov = np.cov(array, rowvar=False, bias=False)
        
    else:
        raise ValueError(f"Unknown cov_type: {cov_type}. Supported types are 'normal', 'subsample', 'jk'")
    
    # Apply combined correction factor (cov_type base + optional Hartlab + volume)
    cov_factor = get_cov_factor(array, cov_type, use_Hartlab, volume_factor)
    cov = cov * cov_factor

    if symmetrize:
        cov = 0.5 * (cov + cov.T)

    return cov


def get_cov_matrix_from_list(array_list, cov_type="normal", need_slice=slice(None, None, None),
                             use_Hartlab=False, volume_factor=1.0, cont_only_diag=True,
                             symmetrize=True):
    """Compute a covariance matrix from a list of arrays.

    Parameters
    ----------
    array_list : sequence of ndarray
        Arrays containing samples in the same format accepted by
        :func:`get_cov_matrix`.  Each array is interpreted as a separate
        (uncorrelated) data set when ``cont_only_diag`` is ``True``.
    cov_type : str, optional
        Covariance type passed to :func:`get_cov_matrix`.
    need_slice : slice, optional
        Feature slice passed to :func:`get_cov_matrix`.
    use_Hartlab : bool, optional
        Whether to apply the Hartlap correction, passed to
        :func:`get_cov_matrix`.
    volume_factor : float, optional
        Additional covariance scaling, passed to :func:`get_cov_matrix`.
    symmetrize : bool, optional
        Whether to explicitly symmetrize each covariance block before
        returning the result, by default True.
    cont_only_diag : bool, optional
        If ``True`` (default), compute one covariance matrix per array and
        combine them as a block diagonal matrix.  If ``False``, concatenate
        all arrays along the sample axis before computing one covariance
        matrix.

    Returns
    -------
    ndarray
        The resulting covariance matrix.

    Raises
    ------
    ValueError
        If ``array_list`` is empty or arrays cannot be concatenated when
        ``cont_only_diag`` is ``False``.
    """
    if not isinstance(array_list, (list, tuple)):
        raise TypeError("array_list must be a list or tuple of arrays")
    if len(array_list) == 0:
        raise ValueError("array_list must contain at least one array")

    if not cont_only_diag:
        # Let numpy raise a useful error if arrays have incompatible feature
        # dimensions; get_cov_matrix then performs the requested slicing and
        # covariance correction.
        try:
            concatenated_array = np.concatenate(
                [np.asarray(array) for array in array_list], axis=0
            )
        except ValueError as exc:
            raise ValueError(
                "All arrays must have compatible shapes for concatenation"
            ) from exc
        return get_cov_matrix(
            concatenated_array, cov_type=cov_type, need_slice=need_slice,
            use_Hartlab=use_Hartlab, volume_factor=volume_factor,
            symmetrize=symmetrize,
        )

    covariance_list = [
        np.atleast_2d(get_cov_matrix(
            np.asarray(array), cov_type=cov_type, need_slice=need_slice,
            use_Hartlab=use_Hartlab, volume_factor=volume_factor,
            symmetrize=symmetrize,
        ))
        for array in array_list
    ]

    total_features = sum(cov.shape[0] for cov in covariance_list)
    covariance_matrix = np.zeros(
        (total_features, total_features),
        dtype=np.result_type(*[cov.dtype for cov in covariance_list])
    )
    offset = 0
    for cov in covariance_list:
        n_features = cov.shape[0]
        covariance_matrix[offset:offset + n_features,
                          offset:offset + n_features] = cov
        offset += n_features

    return covariance_matrix


def get_std_array_from_cov(cov_matrix):
    return np.sqrt(np.diag(cov_matrix))

def box_shift_perodic(data, shift, boxsize, inplace=False):
    """
    Apply periodic boundary conditions to shift box positions.
    
    Parameters
    ----------
    data : ndarray
        Input data array with shape (N, D), where D >= 3.
        First three columns are x, y, z coordinates.
    shift : array_like
        Three-element sequence (dx, dy, dz) controlling translation distances.
        Can be list, tuple, or numpy array.
    boxsize : float or array_like
        Size of the box. If float, assumes cubic box of that size.
        If array-like, should have 3 elements for (Lx, Ly, Lz).
    inplace : bool, optional
        Whether to modify the input data in-place, by default False
    
    Returns
    -------
    ndarray
        New data array with shifted coordinates under periodic boundary conditions.
        Same shape as input data.
    """
    import numpy as np
    
    if not inplace:
        data = data.copy()
    shift = np.asarray(shift, dtype=float)
    boxsize = np.asarray(boxsize, dtype=float)
    
    if data.ndim != 2:
        raise ValueError("Input data must be 2D array")
    if data.shape[1] < 3:
        raise ValueError("Input data must have at least 3 columns")
    if shift.shape != (3,):
        raise ValueError("Shift must be a 3-element sequence")
    if boxsize.ndim == 0:
        boxsize = np.array([boxsize, boxsize, boxsize])
    elif boxsize.shape != (3,):
        raise ValueError("Boxsize must be scalar or 3-element sequence")
    
    # Apply shift to first three columns (x, y, z)
    data[:, :3] += shift
    
    # Apply periodic boundary conditions with given box size
    data[:, 0] = data[:, 0] % boxsize[0]
    data[:, 1] = data[:, 1] % boxsize[1]
    data[:, 2] = data[:, 2] % boxsize[2]
    
    return data
