import numpy as np


class PCAModule:
    """
    Principal Component Analysis via full Singular Value Decomposition.

    Instead of computing the covariance matrix explicitly (which can be
    numerically unstable for wide matrices), this implementation centres
    the data and factorises it directly:

        X_centered = U · S · Vᵀ

    The rows of Vᵀ are the principal directions (eigenvectors of XᵀX),
    and the singular values encode the variance each direction captures.

    Parameters
    ----------
    n_components : int or None
        Number of components to keep.  If None, all components are kept.

    Attributes (available after fit)
    --------------------------------
    components_              : ndarray of shape (n_components, n_features)
    mean_                    : ndarray of shape (n_features,)
    singular_values_         : ndarray of shape (n_components,)
    explained_variance_      : ndarray of shape (n_components,)
    explained_variance_ratio_: ndarray of shape (n_components,)
    n_samples_               : int
    n_features_              : int
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.singular_values_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_samples_ = None
        self.n_features_ = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X):
        """
        Fit the PCA model on data matrix X.

        Steps
        -----
        1. Centre the data:           X_c = X - μ
        2. Economy SVD:               X_c = U · diag(s) · Vᵀ
        3. Keep top-k components:     Vk  = Vᵀ[:k]
        4. Explained variance:        λᵢ  = sᵢ² / (n - 1)
        5. Explained variance ratio:  rᵢ  = λᵢ / Σλ
        """
        n_samples, n_features = X.shape
        self.n_samples_ = n_samples
        self.n_features_ = n_features

        # 1. Centre
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # 2. Economy SVD  (never compute the full  n×n  U)
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # 3. Retain k components
        if self.n_components is None:
            self.n_components = n_features
        self.components_ = Vt[: self.n_components]
        self.singular_values_ = S[: self.n_components]

        # 4. Explained variance  (unbiased estimator)
        all_variances = (S ** 2) / (n_samples - 1)
        total_variance = np.sum(all_variances)
        self.explained_variance_ = all_variances[: self.n_components]
        self.explained_variance_ratio_ = (all_variances / total_variance)[: self.n_components]

        return self

    def transform(self, X):
        """
        Project X onto the first k principal directions.

            X_pca = (X - μ) · Vkᵀ        shape: (n_samples, k)
        """
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        """Convenience: fit then transform."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_pca):
        """
        Map reduced data back to the original feature space.

            X̂ = X_pca · Vk + μ

        Because we keep only k < d components, X̂ is a *lossy*
        reconstruction of the original X.
        """
        return X_pca @ self.components_ + self.mean_

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def reconstruction_error(self, X):
        """
        Compute the root-mean-square reconstruction error (RMSE).

            RMSE = √( (1/n) · Σ ‖xᵢ - x̂ᵢ‖² )

        A smaller RMSE means the chosen k captures the data well.
        """
        X_reconstructed = self.inverse_transform(self.transform(X))
        return np.sqrt(np.mean((X - X_reconstructed) ** 2))

    @property
    def loadings(self):
        """
        Feature loadings matrix (n_features × k).

        Each column shows how strongly every original feature
        contributes to that principal component.
        """
        return self.components_.T

    def cumulative_variance(self):
        """Return cumulative explained variance ratio array."""
        return np.cumsum(self.explained_variance_ratio_)
