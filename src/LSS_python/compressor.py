"""Data compression module for cosmological MCMC fitting.

This module provides a unified interface for three data compression algorithms:
PCA (Principal Component Analysis), KL (Karhunen-Loève transform), and MOPED
(MOPED Algorithm for Parameter Estimation and Data Compression).
"""

import numpy as np
from pathlib import Path
from typing import List
from scipy import linalg
from scipy.linalg import eigh
from sklearn.decomposition import PCA
import joblib


def get_PCA_n_from_noise(X_signal, X_noise):
    """Determine the number of PCA components to keep by comparing signal and
    noise standard deviations in the PCA space.

    Algorithm:
        1. Fit a full PCA (all components) on ``X_signal``.
        2. Transform both ``X_signal`` and ``X_noise`` into the PCA space.
        3. Compute the per-component covariance matrices for the transformed
           signal and noise, and take the square root of the diagonal
           (i.e. standard deviations).
        4. Count how many leading components satisfy
           ``std_signal > std_noise``.

    Parameters
    ----------
    X_signal : ndarray, shape (n_samples, n_features)
        Training signal data.
    X_noise : ndarray, shape (n_samples_var, n_features)
        Noise / variance data. The first dimension may differ from
        ``X_signal``, but the second dimension (n_features) must match.

    Returns
    -------
    n_selected : int
        Number of components whose signal standard deviation exceeds the
        corresponding noise standard deviation.

    Raises
    ------
    ValueError
        If inputs are not 2D, feature dimensions mismatch, or no component
        satisfies the criterion.
    """
    X_signal = np.asarray(X_signal, dtype=np.float64)
    X_noise = np.asarray(X_noise, dtype=np.float64)

    if X_signal.ndim != 2:
        raise ValueError(f"X_signal must be 2D, got shape {X_signal.shape}")
    if X_noise.ndim != 2:
        raise ValueError(f"X_noise must be 2D, got shape {X_noise.shape}")
    if X_noise.shape[1] != X_signal.shape[1]:
        raise ValueError(
            f"X_noise has {X_noise.shape[1]} features, "
            f"but X_signal has {X_signal.shape[1]} features"
        )

    # Fit a full PCA on signal data
    pca_full = PCA(n_components=None)
    pca_full.fit(X_signal)

    # Transform both datasets to the PCA space
    signal_transformed = pca_full.transform(X_signal)
    noise_transformed = pca_full.transform(X_noise)

    # Compute covariance matrices in PCA space and extract std per component
    cov_signal = np.cov(signal_transformed, rowvar=False)
    cov_noise = np.cov(noise_transformed, rowvar=False)

    std_signal = np.sqrt(np.diag(cov_signal))
    std_noise = np.sqrt(np.diag(cov_noise))

    # Select components where signal std exceeds noise std
    mask = std_signal > std_noise
    selected_indices = np.where(mask)[0]

    if len(selected_indices) == 0:
        raise ValueError(
            "No components satisfy std_signal > std_noise. "
            "All signal standard deviations are smaller than noise "
            "standard deviations. Consider adjusting the data or providing "
            "an explicit n_components value."
        )

    return int(len(selected_indices))

class Compressor:
    """Data compression using various algorithms (PCA, KL, MOPED).

    The compression method is fixed at initialization. All required parameters
    for training must be provided to the fit() method. The class does not infer
    any parameters automatically - users must provide all necessary information.

    Parameters
    ----------
    method : str
        Compression method. Options: 'pca', 'kl', 'moped'.

    Attributes
    ----------
    method : str
        The compression method used.
    is_fitted : bool
        Whether the compressor has been fitted.
    n_components : int
        Number of components after compression.

    Examples
    --------
    >>> # PCA compression
    >>> compressor = Compressor(method='pca')
    >>> compressor.fit(X_signal_train, n_components=10)
    >>> X_compressed = compressor.transform(X_test)

    >>> # KL compression with signal and noise arrays.  The threshold applies
    >>> # to the signal-to-noise *variance ratio* lambda.
    >>> compressor = Compressor(method='kl')
    >>> compressor.fit(
    ...     X_signal=signal_train,
    ...     X_noise=noise_train,
    ...     snr_variance_threshold=1.0,
    ... )
    >>> X_compressed = compressor.transform(X_test)

    >>> # MOPED compression with precomputed parameter points and function values
    >>> compressor = Compressor(method='moped')
    >>> # parameter_points: shape (n_params, 2, n_params)
    >>> # function_values: shape (n_params, 2, n_features)
    >>> compressor.fit(
    ...     parameter_points=pts,
    ...     function_values=vals,
    ...     cov_matrix=C
    ... )
    >>> X_compressed = compressor.transform(X_test)
    >>> print(compressor.get_fisher_matrix())  # Access the computed Fisher matrix
    """

    def __init__(self, method: str):
        """Initialize the Compressor.

        Parameters
        ----------
        method : str
            Compression method. Options: 'pca', 'kl', 'moped'.

        Raises
        ------
        ValueError
            If method is not one of the valid options.
        """
        valid_methods = ('pca', 'kl', 'moped')
        if method not in valid_methods:
            raise ValueError(
                f"Invalid method '{method}'. Must be one of {valid_methods}."
            )

        self.method = method
        self.is_fitted = False
        self.n_components = None

        # Internal state for each method
        self._pca = None  # sklearn PCA instance
        self._mean = None  # Mean vector for centering
        self._projection = None  # Projection matrix (for KL and MOPED)
        self._eigenvalues_all = None  # Backward-compatible KL eigenvalue alias.
        self._kl_variance_ratios = None  # Signal/noise variance ratios for KL.
        self._moped_coefficients = None  # MOPED compression coefficients
        self._fisher_matrix = None  # Fisher information matrix (for MOPED)

    def get_fisher_matrix(self):
        """Get the Fisher information matrix for the MOPED training covariance.

        This method is only available for MOPED compression. An error is
        raised if the compressor uses a different method.

        Returns
        -------
        fisher_matrix : ndarray or None
            Fisher information matrix with shape (n_params, n_params) if
            computed during fitting (only available for MOPED method),
            otherwise None.

        Raises
        ------
        RuntimeError
            If the compressor method is not 'moped'.
        """
        if self.method != 'moped':
            raise RuntimeError(
                f"Fisher matrix is only available for MOPED compression, "
                f"but the compressor uses method '{self.method}'."
            )
        return self._fisher_matrix

    def fit(self, X_signal=None, *, n_components=None, pca_ratio_sum_max=None,
            X_noise=None, snr_variance_threshold=None, snr_threshold=None,
            fiducial_array=None, parameter_points=None, function_values=None,
            cov_matrix=None, cov_noise=None):
        """Fit the compression model.

        Parameters
        ----------
        X_signal : ndarray, shape (n_samples, n_features), optional
            Training signal data. Required for PCA and KL methods.
            For MOPED, this parameter is ignored.

        # PCA-specific parameters
        n_components : int, optional
            Number of components to keep. Required for PCA if X_noise is not
            provided. If None and X_noise is provided, automatically determine
            components using std_signal > std_noise criterion.
        pca_ratio_sum_max : float, optional
            Minimum cumulative explained variance ratio (between 0 and 1).
            When provided, n_components is automatically determined to retain
            the minimum prefix whose cumulative explained variance ratio
            reaches this value (>= threshold). If n_components is also provided,
            a warning is issued and n_components is ignored.
        X_noise : ndarray, shape (n_samples_var, n_features), optional
            Noise/variance data for automatic component selection. Only used
            when n_components is None.

        cov_noise : ndarray, shape (n_features, n_features), optional
            Precomputed positive-definite noise covariance for KL or MOPED.
            For KL, mutually exclusive with X_noise. For MOPED, this is the
            covariance used to construct the weights and is mutually exclusive
            with cov_matrix. Estimate any held-out likelihood covariance
            separately after applying transform().

        # KL-specific parameters
        snr_variance_threshold : float, optional
            Signal-to-noise variance-ratio threshold required for KL
            compression.  The generalized KL eigenvalue is
            ``lambda = Var(signal_mode) / Var(noise_mode)``; retain modes
            with ``lambda >= snr_variance_threshold``.  This is a
            power/variance ratio, not an amplitude SNR.  For an amplitude
            SNR threshold ``rho``, pass ``rho ** 2`` here.
        snr_threshold : float, optional
            Deprecated alias for ``snr_variance_threshold``.  It is retained
            for compatibility and has the same variance-ratio meaning.

        # MOPED-specific parameters
        fiducial_array : ndarray, shape (n_features,), optional
            Fiducial array. Optional for MOPED compression; if provided,
            used only for dimension tracking, not for centering.
        parameter_points : ndarray, shape (n_params, 2, n_params), optional
            Precomputed parameter points in structured format.
            parameter_points[i, 0] = parameter vector with parameter i perturbed upward
            parameter_points[i, 1] = parameter vector with parameter i perturbed downward
            Required for MOPED compression.
        function_values : ndarray, shape (n_params, 2, n_output), optional
            Precomputed function values matching parameter_points.
            function_values[i, 0] = f(parameter_points[i, 0])
            function_values[i, 1] = f(parameter_points[i, 1])
            Required for MOPED compression.
        cov_matrix : ndarray, shape (n_features, n_features), optional
            Compatibility name for the MOPED training covariance. Supply
            either cov_noise or cov_matrix for MOPED.

        Returns
        -------
        self : Compressor
            Fitted compressor.

        Raises
        ------
        ValueError
            If required parameters are missing for the specified method.

        Examples
        --------
        >>> # PCA compression with explicit n_components
        >>> compressor = Compressor(method='pca')
        >>> compressor.fit(X_signal_train, n_components=10)

        >>> # PCA compression with automatic component selection
        >>> compressor = Compressor(method='pca')
        >>> compressor.fit(X_signal_train, X_noise=noise_train)

        >>> # PCA compression with cumulative variance threshold
        >>> compressor = Compressor(method='pca')
        >>> compressor.fit(X_signal_train, pca_ratio_sum_max=0.95)

        >>> # KL compression; lambda is a signal/noise variance ratio
        >>> compressor = Compressor(method='kl')
        >>> compressor.fit(
        ...     X_signal_train,
        ...     X_noise=noise_train,
        ...     snr_variance_threshold=1.0,
        ... )

        >>> # MOPED compression
        >>> compressor = Compressor(method='moped')
        >>> compressor.fit(
        ...     parameter_points=pts,      # shape (n_params, 2, n_params)
        ...     function_values=vals,      # shape (n_params, 2, n_features)
        ...     cov_matrix=C
        ... )
        >>> print(compressor.get_fisher_matrix())
    """
        import warnings

        if self.method == 'kl':
            if (
                snr_variance_threshold is not None
                and snr_threshold is not None
            ):
                raise ValueError(
                    "Specify only snr_variance_threshold; snr_threshold is "
                    "its deprecated compatibility alias."
                )
            if snr_variance_threshold is None and snr_threshold is not None:
                warnings.warn(
                    "snr_threshold is deprecated; use "
                    "snr_variance_threshold to make the KL variance-ratio "
                    "meaning explicit.",
                    FutureWarning,
                    stacklevel=2,
                )
                snr_variance_threshold = snr_threshold

        # Handle pca_ratio_sum_max: if provided, n_components will be ignored with a warning
        if pca_ratio_sum_max is not None and n_components is not None:
            warnings.warn(
                f"Both n_components ({n_components}) and pca_ratio_sum_max ({pca_ratio_sum_max}) "
                f"are provided. n_components will be ignored; pca_ratio_sum_max takes precedence.",
                UserWarning
            )
            n_components = None  # Override to let pca_ratio_sum_max control

        if self.method == 'moped':
            # For MOPED, X_signal is ignored; fiducial_array is optional
            # (provided for compatibility but not used for centering)
            if fiducial_array is not None:
                self._mean = np.asarray(fiducial_array, dtype=np.float64)
                if self._mean.ndim != 1:
                    raise ValueError(
                        f"fiducial_array must be 1D, got shape {self._mean.shape}"
                    )
            else:
                # Use a placeholder mean for dimension tracking; MOPED does not center
                self._mean = None
            # X_signal is ignored for MOPED
            X_signal = None
        else:
            # PCA and KL require X_signal
            if X_signal is None:
                raise ValueError(
                    f"X_signal is required for {self.method.upper()} compression"
                )
            X_signal = np.asarray(X_signal, dtype=np.float64)
            if X_signal.ndim != 2:
                raise ValueError(f"X_signal must be 2D, got shape {X_signal.shape}")
            n_samples, n_features = X_signal.shape
            if n_samples == 0:
                raise ValueError("X_signal must have at least one sample")
            self._mean = np.mean(X_signal, axis=0)

        if cov_noise is not None and self.method == 'pca':
            raise ValueError("cov_noise is only supported for KL and MOPED compression")

        # Dispatch to method-specific fit
        if self.method == 'pca':
            self._fit_pca(X_signal, n_components=n_components, pca_ratio_sum_max=pca_ratio_sum_max, X_noise=X_noise)
        elif self.method == 'kl':
            self._fit_kl(
                X_signal,
                X_noise=X_noise,
                snr_variance_threshold=snr_variance_threshold,
                cov_noise=cov_noise,
            )
        elif self.method == 'moped':
            if cov_noise is not None and cov_matrix is not None:
                raise ValueError("cov_noise and cov_matrix are mutually exclusive for MOPED")
            self._fit_moped(
                X_signal,
                parameter_points=parameter_points,
                function_values=function_values,
                cov_matrix=cov_noise if cov_noise is not None else cov_matrix,
            )

        self.is_fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply compression to data.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features) or (n_features,)
            Data to compress. Accepts both 1D vectors and 2D arrays.

        Returns
        -------
        X_compressed : ndarray, shape (n_samples, n_components) or (n_components,)
            Compressed data. Shape matches input: if input is 1D, output is 1D;
            if input is 2D, output is 2D.

        Raises
        ------
        RuntimeError
            If transform is called before fit.
        ValueError
            If input data shape doesn't match expected dimensions.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "This Compressor instance is not fitted yet. Call fit() first."
            )

        X = np.asarray(X, dtype=np.float64)

        # Handle 1D input: convert to 2D and track for output
        if X.ndim == 1:
            X = X.reshape(1, -1)
            return_1d = True
        elif X.ndim == 2:
            return_1d = False
        else:
            raise ValueError(f"X must be 1D or 2D, got {X.ndim}D with shape {X.shape}")

        n_features_expected = len(self._mean)
        if X.shape[1] != n_features_expected:
            raise ValueError(
                f"X has {X.shape[1]} features, but fitted with {n_features_expected} features"
            )

        # Apply method-specific transform
        if self.method == 'pca':
            # sklearn's PCA.transform performs the centering itself.  Do not
            # subtract ``self._mean`` here, otherwise the data are centered
            # twice and the result is not a standard PCA score.
            X_compressed = self._transform_pca(X)
        elif self.method == 'kl':
            # KL: center the data first
            X_centered = X - self._mean
            X_compressed = self._transform_kl(X_centered)
        elif self.method == 'moped':
            # MOPED: no centering, apply directly to data
            X_compressed = self._transform_moped(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # If input was 1D, squeeze output back to 1D
        if return_1d:
            X_compressed = X_compressed.squeeze(axis=0)

        return X_compressed

    def fit_transform(self, X_signal: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Fit and transform in one step.

        Parameters
        ----------
        X_signal : ndarray, shape (n_samples, n_features) or (n_features,)
            Training signal data. Accepts both 1D vectors and 2D arrays.
        *args, **kwargs
            Method-specific parameters.

        Returns
        -------
        X_compressed : ndarray, shape (n_samples, n_components) or (n_components,)
            Compressed data. Shape matches input: if input is 1D, output is 1D;
            if input is 2D, output is 2D.
        """
        self.fit(X_signal, *args, **kwargs)
        return self.transform(X_signal)

    # =========================================================================
    # PCA implementation
    # =========================================================================

    def _fit_pca(self, X_signal, n_components=None, pca_ratio_sum_max=None, X_noise=None):
        """Fit PCA compression.

        Parameters
        ----------
        X_signal : ndarray, shape (n_samples, n_features)
            Training signal data.
        n_components : int, optional
            Number of components to keep. If None and X_noise is provided,
            automatically determine the number of components using the criterion
            std_signal > std_noise. If an integer is provided, use that exact
            number of components from standard PCA (X_noise is ignored).
        pca_ratio_sum_max : float, optional
            Minimum cumulative explained variance ratio (between 0 and 1).
            When provided, n_components is automatically determined as the
            minimum prefix whose cumulative explained variance ratio reaches
            this value (>= threshold). Takes precedence over n_components.
        X_noise : ndarray, shape (n_samples_var, n_features), optional
            Noise/variance data containing cosmological variance information.
            The first dimension can differ from X_signal, but the second dimension
            (n_features) must match. Only used when n_components is None.
            If provided and n_components is None, the compression will
            automatically determine components by:
            1. Fitting a temporary PCA on signal data X_signal
            2. Transforming both X_signal and X_noise to the PCA space
            3. Computing the covariance matrices separately for signal and noise data
            4. Retaining principal components where std_signal > std_noise

        Notes
        -----
        When n_components is explicitly provided (and pca_ratio_sum_max is None),
        X_noise is ignored and standard PCA is performed, selecting the top
        n_components by explained variance.

        When pca_ratio_sum_max is provided, it takes precedence and n_components
        is ignored (with a warning issued in the fit method). The selection is
        the minimum prefix length k whose cumulative explained-variance ratio
        reaches pca_ratio_sum_max (>= threshold). If even the full cumulative
        ratio cannot reach the threshold, a ValueError is raised.

        When n_components is None and X_noise is provided, the algorithm
        separately computes the covariance matrices for signal and noise data
        in the PCA space, then retains components where the signal standard
        deviation exceeds the noise standard deviation (std_signal > std_noise).
        """
        # If pca_ratio_sum_max is specified, use cumulative variance ratio to determine n_components
        if pca_ratio_sum_max is not None:
            if not (0 < pca_ratio_sum_max <= 1):
                raise ValueError(
                    f"pca_ratio_sum_max must be in (0, 1], got {pca_ratio_sum_max}"
                )
            # Fit PCA with all components first to get explained variance ratios
            self._pca = PCA(n_components=None)
            self._pca.fit(X_signal)
            # Get cumulative explained variance ratio
            cum_ratio = np.cumsum(self._pca.explained_variance_ratio_)
            # Find the minimum prefix length whose cumulative ratio reaches
            # pca_ratio_sum_max (>= threshold)
            n_selected = int(np.searchsorted(cum_ratio, pca_ratio_sum_max, side='left') + 1)
            if n_selected > cum_ratio.size or cum_ratio[n_selected - 1] < pca_ratio_sum_max:
                raise ValueError(
                    f"No PCA prefix reaches pca_ratio_sum_max={pca_ratio_sum_max}; "
                    f"total cumulative ratio is {cum_ratio[-1]:.6f}"
                )
            if n_selected > 1 and cum_ratio[n_selected - 2] >= pca_ratio_sum_max:
                # Consistency check: the prefix must be minimal
                raise RuntimeError(
                    "Variance-prefix search did not return the minimal valid mode count"
                )
            # Retrain PCA with the selected number of components
            self._pca = PCA(n_components=n_selected)
            self._pca.fit(X_signal)
            self.n_components = n_selected
            return

        # If n_components is specified, ignore X_noise and use standard PCA
        if n_components is not None:
            if not isinstance(n_components, int) or n_components <= 0:
                raise ValueError(
                    f"n_components must be a positive integer or None, "
                    f"got {n_components} of type {type(n_components).__name__}"
                )
            self._pca = PCA(n_components=n_components)
            self._pca.fit(X_signal)
            self.n_components = self._pca.n_components
            return

        # n_components is None: use automatic selection if X_noise provided
        # Fit PCA on signal data (keep all components for flexibility)
        self._pca = PCA(n_components=None)
        self._pca.fit(X_signal)

        if X_noise is not None:
            # Use external helper to determine the number of components
            n_selected = get_PCA_n_from_noise(X_signal, X_noise)

            # Retrain PCA with the selected number of components
            self._pca = PCA(n_components=n_selected)
            self._pca.fit(X_signal)
            self.n_components = n_selected
        else:
            # Standard PCA without noise data
            self.n_components = self._pca.n_components

    def _transform_pca(self, X):
        """Transform using fitted PCA."""
        return self._pca.transform(X)

    # =========================================================================
    # KL (Karhunen-Loève) implementation
    # =========================================================================

    def _fit_kl(self, X_signal, X_noise=None, snr_variance_threshold=None, *, cov_noise=None):
        """Fit KL compression using generalized eigenvalue decomposition.

        Solves the generalized eigenvalue problem:
            C_signal * v = λ * C_noise * v
        where λ is the signal-to-noise variance ratio of each mode.  Its
        square root is the corresponding amplitude SNR.

        Parameters
        ----------
        X_signal : ndarray, shape (n_samples, n_features)
            Signal training data (used to compute mean for centering and cov_signal).
        X_noise : ndarray, shape (n_samples_var, n_features), optional
            Noise/variance data. If provided, cov_noise is computed from this array.
            The first dimension can differ from X_signal, but the second dimension
            (n_features) must match. If both noise inputs are omitted, use identity.
        cov_noise : ndarray, shape (n_features, n_features), optional
            Precomputed positive-definite noise covariance. Mutually exclusive
            with X_noise.
        snr_variance_threshold : float, required
            Signal-to-noise variance-ratio threshold. Keep all modes with
            λ >= snr_variance_threshold.  To select an amplitude SNR of at
            least rho, use snr_variance_threshold=rho**2.

        Raises
        ------
        ValueError
            If any required parameter is missing or shapes mismatch.
        """
        # Validate required parameters
        if snr_variance_threshold is None:
            raise ValueError(
                "snr_variance_threshold is required for KL compression"
            )
        if (
            not np.isscalar(snr_variance_threshold)
            or not np.isfinite(snr_variance_threshold)
            or snr_variance_threshold < 0.0
        ):
            raise ValueError(
                "snr_variance_threshold must be a finite scalar greater "
                "than or equal to zero"
            )

        # Compute cov_signal from X_signal
        cov_signal = np.cov(X_signal, rowvar=False)

        if X_noise is not None and cov_noise is not None:
            raise ValueError("X_noise and cov_noise are mutually exclusive")

        if X_noise is not None:
            X_noise = np.asarray(X_noise, dtype=np.float64)
            if X_noise.ndim != 2:
                raise ValueError(f"X_noise must be 2D, got shape {X_noise.shape}")
            if X_noise.shape[1] != X_signal.shape[1]:
                raise ValueError(
                    f"X_noise has {X_noise.shape[1]} features, "
                    f"but X_signal has {X_signal.shape[1]} features"
                )
            cov_noise = np.cov(X_noise, rowvar=False)
        elif cov_noise is None:
            # Use identity matrix (no noise weighting)
            n_features = X_signal.shape[1]
            cov_noise = np.eye(n_features)
        else:
            cov_noise = np.asarray(cov_noise, dtype=np.float64)
            if not np.all(np.isfinite(cov_noise)):
                raise ValueError("cov_noise must contain only finite values")

        n_features = len(self._mean)
        if cov_signal.shape != (n_features, n_features):
            raise ValueError(
                f"cov_signal shape {cov_signal.shape} doesn't match "
                f"expected ({n_features}, {n_features})"
            )
        if cov_noise.shape != (n_features, n_features):
            raise ValueError(
                f"cov_noise shape {cov_noise.shape} doesn't match "
                f"expected ({n_features}, {n_features})"
            )

        # Solve generalized eigenvalue problem: C_signal * v = λ * C_noise * v
        # Use eigh for symmetric positive definite matrices
        # eigenvalues are sorted in ascending order
        eigenvalues, eigenvectors = eigh(cov_signal, cov_noise)

        # The generalized eigenvalues are signal/noise variance ratios.
        # Sort by descending ratio.
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Select modes with signal/noise variance ratio >= threshold.
        mask = eigenvalues >= snr_variance_threshold
        n_selected = np.sum(mask)

        if n_selected == 0:
            raise ValueError(
                "No modes with signal/noise variance ratio >= "
                f"{snr_variance_threshold}. Maximum ratio is "
                f"{np.max(eigenvalues):.3f}"
            )

        # Store projection matrix (each column is an eigenvector)
        self._projection = eigenvectors[:, mask]
        self.n_components = n_selected
        self._kl_variance_ratios = eigenvalues
        # Keep the previous private attribute for serialized-model and
        # downstream compatibility.  Its values have always been lambda.
        self._eigenvalues_all = eigenvalues

    def _transform_kl(self, X_centered):
        """Transform using fitted KL projection.

        Parameters
        ----------
        X_centered : ndarray, shape (n_samples, n_features)
            Centered data (X_signal - mean).

        Returns
        -------
        X_compressed : ndarray, shape (n_samples, n_components)
            Compressed data.
        """
        return X_centered @ self._projection

    # =========================================================================
    # MOPED implementation
    # =========================================================================

    def _fit_moped(self, X_signal, parameter_points, function_values, cov_matrix, **kwargs):
        """Fit MOPED compression.

        MOPED (MOPED Algorithm for Parameter Estimation and Data Compression)
        compresses data to match the number of parameters while preserving
        Fisher information.

        The compression coefficients are computed as:
            b_i = (∂μ/∂θ_i)^T @ C^{-1} / sqrt((∂μ/∂θ_i)^T @ C^{-1} @ (∂μ/∂θ_i))

        Note: X_signal parameter is ignored for MOPED. The `fiducial_array`
        parameter (provided in fit()) is optional and only used for dimension
        tracking; it is NOT used for centering the data during transformation.

        Parameters
        ----------
        X_signal : None
            Ignored. Included for API consistency with other methods.
        parameter_points : ndarray, shape (n_params, 2, n_params), required
            Parameter values at which the model function was evaluated.
            parameter_points[i, 0] = parameter vector with parameter i perturbed upward
            parameter_points[i, 1] = parameter vector with parameter i perturbed downward
        function_values : ndarray, shape (n_params, 2, n_features), required
            Model function values at the corresponding parameter_points.
        cov_matrix : ndarray, shape (n_features, n_features), required
            Covariance matrix. Must be provided explicitly.

        Raises
        ------
        ValueError
            If any required parameter is missing or if shapes are incorrect.
        """
        from LSS_python.fisher import cal_Fisher_matrix_from_precomputed

        # Validate required parameters
        if parameter_points is None:
            raise ValueError("parameter_points is required for MOPED compression")
        if function_values is None:
            raise ValueError("function_values is required for MOPED compression")
        if cov_matrix is None:
            raise ValueError("cov_matrix is required for MOPED compression")

        parameter_points = np.asarray(parameter_points, dtype=np.float64)
        function_values = np.asarray(function_values, dtype=np.float64)
        
        # Validate shapes
        if parameter_points.ndim != 3 or parameter_points.shape[1] != 2:
            raise ValueError(
                f"parameter_points must have shape (n_params, 2, n_params), "
                f"got {parameter_points.shape}"
            )
        if function_values.ndim != 3 or function_values.shape[:2] != (parameter_points.shape[0], 2):
            raise ValueError(
                f"function_values must have shape (n_params, 2, n_features), "
                f"got {function_values.shape}"
            )
        
        n_params = parameter_points.shape[0]
        n_features = function_values.shape[2]

        # Determine n_features from cov_matrix (since fiducial_array is optional)
        cov_matrix = np.asarray(cov_matrix, dtype=np.float64)
        if cov_matrix.shape[0] != n_features:
            raise ValueError(
                f"cov_matrix shape {cov_matrix.shape} doesn't match "
                f"n_features {n_features} from function_values"
            )
        # Set mean for dimension tracking if not already set
        if self._mean is None:
            self._mean = np.zeros(n_features)

        # Validate covariance matrix shape
        if cov_matrix.shape != (n_features, n_features):
            raise ValueError(
                f"cov_matrix shape {cov_matrix.shape} doesn't match "
                f"expected ({n_features}, {n_features})"
            )

        # Compute covariance inverse
        try:
            cov_inv = linalg.inv(cov_matrix)
        except linalg.LinAlgError:
            # Use pseudo-inverse if singular
            cov_inv = linalg.pinv(cov_matrix)

        # Compute delta from parameter_points
        # delta_i = (parameter_points[i, 0, i] - parameter_points[i, 1, i]) / 2
        delta = np.zeros(n_params, dtype=np.float64)
        for i in range(n_params):
            delta[i] = (parameter_points[i, 0, i] - parameter_points[i, 1, i]) / 2.0
            if np.abs(delta[i]) < 1e-15:
                raise ValueError(
                    f"delta for parameter {i} is too small: {delta[i]}. "
                    f"Check that parameter_points[{i}, 0] and parameter_points[{i}, 1] "
                    f"differ in the {i}-th component."
                )

        # Compute derivatives from structured data
        # derivatives[:, i] = (function_values[i, 0] - function_values[i, 1]) / (2 * delta[i])
        derivatives = np.zeros((n_features, n_params))
        for i in range(n_params):
            f_plus = function_values[i, 0]   # shape: (n_features,)
            f_minus = function_values[i, 1]  # shape: (n_features,)
            derivatives[:, i] = (f_plus - f_minus) / (2.0 * delta[i])

        # Compute MOPED compression coefficients using equation (13):
        # b_m = [C^{-1} μ,m - Σ_{q=1}^{m-1} (μ,m^T b_q) b_q] / sqrt[μ,m^T C^{-1} μ,m - Σ_{q=1}^{m-1} (μ,m^T b_q)^2]
        self._moped_coefficients = np.zeros((n_features, n_params))
        for i in range(n_params):
            db_dtheta = derivatives[:, i]  # μ,m = ∂μ/∂θ_m

            # Compute sum of squared projections for denominator
            sum_sq_projections = 0.0
            for j in range(i):
                b_j = self._moped_coefficients[:, j]
                # Projection coefficient: μ,m^T b_q
                proj_coeff = b_j @ db_dtheta
                sum_sq_projections += proj_coeff ** 2

            # Original squared norm: μ,m^T C^{-1} μ,m
            original_sq_norm = db_dtheta @ cov_inv @ db_dtheta

            # Denominator: sqrt(original_sq_norm - sum_sq_projections)
            denominator = np.sqrt(original_sq_norm - sum_sq_projections)
            if denominator < 1e-30:
                raise ValueError(
                    f"Derivative for parameter {i} is too small "
                    f"(norm < 1e-30). Check precomputed data."
                )

            # Numerator: C^{-1} [μ,m - Σ b_q (μ,m^T b_q)]
            numerator = cov_inv @ db_dtheta
            for j in range(i):
                b_j = self._moped_coefficients[:, j]
                proj_coeff = b_j @ db_dtheta
                numerator -= proj_coeff * b_j

            self._moped_coefficients[:, i] = numerator / denominator

        self.n_components = n_params

        # Compute and store Fisher information matrix
        self._fisher_matrix = cal_Fisher_matrix_from_precomputed(
            parameter_points, function_values, cov_matrix
        )

    def _transform_moped(self, X):
        """Transform using fitted MOPED coefficients.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Data to compress. No centering is applied.

        Returns
        -------
        X_compressed : ndarray, shape (n_samples, n_parameters)
            Compressed data.
        """
        return X @ self._moped_coefficients

    # =========================================================================
    # Save and Load functionality
    # =========================================================================

    def save(self, filepath: str):
        """Save the fitted Compressor to a file.

        Parameters
        ----------
        filepath : str
            Path to the file where the compressor will be saved.
            Recommended extension: .pkl or .joblib

        Raises
        ------
        RuntimeError
            If the compressor has not been fitted yet.

        Examples
        --------
        >>> compressor = Compressor(method='pca')
        >>> compressor.fit(X_train, n_components=10)
        >>> compressor.save('compressor.pkl')
        """
        if not self.is_fitted:
            raise RuntimeError(
                "Cannot save an unfitted Compressor. Call fit() first."
            )

        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: str) -> 'Compressor':
        """Load a fitted Compressor from a file.

        Parameters
        ----------
        filepath : str
            Path to the file from which to load the compressor.

        Returns
        -------
        compressor : Compressor
            The loaded and fitted Compressor instance.

        Examples
        --------
        >>> compressor = Compressor.load('compressor.pkl')
        >>> X_compressed = compressor.transform(X_test)
        """
        return joblib.load(filepath)

class CompressorSeries:
    """Container for a series of compressors."""

    def __init__(self, compressors: List[Compressor]):
        if not isinstance(compressors, list) or len(compressors) == 0:
            raise ValueError("compressors must be a non-empty list of Compressor instances")

        for i, compressor in enumerate(compressors):
            if not isinstance(compressor, Compressor):
                raise TypeError(
                    f"compressors[{i}] must be a Compressor instance, got "
                    f"{type(compressor).__name__}"
                )
            if not compressor.is_fitted:
                raise RuntimeError(
                    f"compressors[{i}] is not fitted. Fit each Compressor before "
                    "building a CompressorSeries."
                )
            if compressor._mean is None:
                raise RuntimeError(
                    f"compressors[{i}] has no fitted input feature definition (_mean is None)."
                )
            if compressor.n_components is None:
                raise RuntimeError(
                    f"compressors[{i}] has no fitted output dimension (n_components is None)."
                )

        for i in range(len(compressors) - 1):
            output_dim = compressors[i].n_components
            next_input_dim = len(compressors[i + 1]._mean)
            if output_dim != next_input_dim:
                raise ValueError(
                    f"Dimension mismatch between compressors[{i}] and compressors[{i + 1}]: "
                    f"output_dim={output_dim} != next_input_dim={next_input_dim}"
                )

        self.compressors = compressors
        self.names = [compressor.name for compressor in compressors]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply each compressor's transform sequentially."""
        X_transformed = X
        for compressor in self.compressors:
            X_transformed = compressor.transform(X_transformed)
        return X_transformed

    def save(self, filepath: str):
        """Save the compressor series to a file via joblib."""
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'CompressorSeries':
        """Load a compressor series from a file via joblib."""
        loaded = joblib.load(filepath)
        if not isinstance(loaded, cls):
            raise TypeError(
                f"Loaded object is {type(loaded).__name__}, expected {cls.__name__}"
            )
        return loaded
