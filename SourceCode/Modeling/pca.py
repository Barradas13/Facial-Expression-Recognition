import numpy as np
import matplotlib.pyplot as plt

from dataclasses import dataclass

@dataclass
class PCAdata:
    
    def __init__(self, data: np.ndarray, property_axis: int = 0) -> None:
        self.data = data
        self.property_axis = property_axis
        self.nproperties = data.shape[property_axis]
        self.nsamples = data.shape[1 - property_axis]
        self.centralized, self.mean = self.centralize(data)
        
        # Force data shape (n_samples, n_features)
        self.centralized = self.centralized.T if property_axis == 0 else self.centralized
    
    def centralize(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        #Subtract the mean along the sample axis to center the data.

        mean = np.nanmean(data, axis=1 - self.property_axis, keepdims=True)
        return (data - mean, mean)

    def compute_cov(self) -> np.ndarray:
        return np.cov(self.centralized, rowvar=False)


@dataclass
class PCAresults:

    projected_data: np.ndarray # The data projected onto the principal components.
    top_k_eigenvectors: np.ndarray # The top k principal component directions.
    top_k_eigenvalues: np.ndarray # The variances associated with the top k components.
    explained_variance_ratio: np.ndarray # The proportion of total variance explained by each of the top k components.
    mean: np.ndarray # The feature-wise mean of the original data.
    property_axis: int = 0

    def inverse_transform(self) -> np.ndarray:
        Z = self.projected_data.T if self.property_axis == 0 else self.projected_data
        X_centered_approx = Z @ self.top_k_eigenvectors.T
        mean = self.mean.T if self.property_axis == 0 else self.mean
        X_approx = X_centered_approx + mean
        return X_approx.T if self.property_axis == 0 else X_approx
    
    def transform(self, X_new: np.ndarray) -> np.ndarray:
        """Project new data onto the fitted principal components using the training mean."""
        mean = self.mean.T if self.property_axis == 0 else self.mean
        X_aligned = X_new.T if self.property_axis == 0 else X_new
        Z = (X_aligned - mean) @ self.top_k_eigenvectors
        return Z if self.property_axis == 1 else Z.T

def pca(data: np.ndarray, property_axis: int = 0, n_components: int = 1, SVD: bool = True) -> PCAresults:

    pca_data = PCAdata(data, property_axis=property_axis)
    valid_mask = np.isfinite(pca_data.centralized).all(axis=1)
    valid_data = pca_data.centralized[valid_mask, :]
    
    if SVD:
        # Singular Value Decomposition of the centered data matrix.
        U, S, Vt = np.linalg.svd(valid_data, full_matrices=False)
        top_k_vec = Vt[:n_components,:].T
        sorted_eigenvalues = (S**2)/(pca_data.nsamples-1)
    else:
        # Eigendecomposition of the covariance matrix.
        eigenvalues, eigenvectors = np.linalg.eigh(pca_data.compute_cov())
        sorted_indices = np.argsort(eigenvalues)[::-1]
        sorted_eigenvalues = eigenvalues[sorted_indices]
        sorted_eigenvectors = eigenvectors[:,sorted_indices]
        top_k_vec = sorted_eigenvectors[:,:n_components]
    
    # Project the centered samples onto the retained components.
    projected_data_raw = valid_data @ top_k_vec
    projected_data = np.full((pca_data.nsamples, n_components), np.nan)
    projected_data[valid_mask, :] = projected_data_raw

    # Fraction of the total variance carried by each retained component.
    evr = sorted_eigenvalues[:n_components] / np.sum(sorted_eigenvalues)

    # projected_data is stored using the caller's orientation: (n_samples, k)
    # for property_axis == 1, and (k, n_samples) for property_axis == 0.
    return PCAresults(
        projected_data=projected_data if property_axis == 1 else projected_data.T,
        top_k_eigenvectors=top_k_vec,
        top_k_eigenvalues=sorted_eigenvalues[:n_components],
        explained_variance_ratio=evr,
        mean=pca_data.mean,
        property_axis=property_axis
    )