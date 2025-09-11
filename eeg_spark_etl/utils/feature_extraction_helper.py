"""
Feature Extraction Helper - Functions for single channel feature extraction

This module contains helper functions for extracting features from single channel EEG data.
All functions expect 1D numpy arrays representing a single channel's time series data.
"""

from typing import Union, List
import numpy as np
from scipy.stats import skew, kurtosis

def band_power(psd_data: np.ndarray) -> float:
    """
    Calculate band power from PSD data.
    
    Args:
        psd_data: 1D array of PSD values for a specific frequency band
    
    Returns:
        float: Mean power in the frequency band
    """
    return float(np.mean(psd_data))

def energy(raw_data: np.ndarray) -> float:
    """
    Calculate energy of the signal.
    
    Args:
        data: 1D array of time series data
    
    Returns:
        float: Energy of the signal
    """
    return float(np.sum(raw_data ** 2))

def mean_value(raw_data: np.ndarray) -> float:
    """
    Calculate mean of the signal.
    
    Args:
        data: 1D array of time series data
    
    Returns:
        float: Mean value
    """
    return float(np.mean(raw_data))

def std_value(raw_data: np.ndarray) -> float:
    """
    Calculate standard deviation of the signal.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Standard deviation
    """
    return float(np.std(raw_data))

def variance_value(raw_data: np.ndarray) -> float:
    """
    Calculate variance of the signal.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Variance
    """
    return float(np.var(raw_data))

def rms_value(raw_data: np.ndarray) -> float:
    """
    Calculate Root Mean Square of the signal.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: RMS value
    """
    return float(np.sqrt(np.mean(raw_data ** 2)))

# * Hjorth Parameters *
def compute_hjorth_mobility(raw_data: np.ndarray) -> np.ndarray:
    dx = np.diff(raw_data, axis=1)
    return np.sqrt(np.var(dx, axis=1) / np.var(raw_data, axis=1))

def compute_hjorth_complexity(raw_data: np.ndarray) -> np.ndarray:
    dx = np.diff(raw_data, axis=1)
    ddx = np.diff(dx, axis=1)
    mobility = compute_hjorth_mobility(raw_data)
    mobility_dx = np.sqrt(np.var(ddx, axis=1) / np.var(dx, axis=1))
    return mobility_dx / mobility

def compute_hjorth_index(raw_data: np.ndarray) -> np.ndarray:
    mobility = compute_hjorth_mobility(raw_data)
    complexity = compute_hjorth_complexity(raw_data)
    return 2 * complexity + 100 / (2 * mobility)

def hjorth_mobility(raw_data: np.ndarray) -> float:
    """
    Calculate Hjorth mobility parameter for single channel.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Hjorth mobility
    """
    # Reshape to 2D for the compute function
    data_2d = raw_data.reshape(1, -1)
    return float(compute_hjorth_mobility(data_2d)[0])

def hjorth_complexity(raw_data: np.ndarray) -> float:
    """
    Calculate Hjorth complexity parameter for single channel.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Hjorth complexity
    """
    # Reshape to 2D for the compute function
    data_2d = raw_data.reshape(1, -1)
    return float(compute_hjorth_complexity(data_2d)[0])

def skewness_value(raw_data: np.ndarray) -> float:
    """
    Calculate skewness of the signal.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Skewness
    """
    return float(skew(raw_data))

def kurtosis_value(raw_data: np.ndarray) -> float:
    """
    Calculate kurtosis of the signal.
    
    Args:
        raw_data: 1D array of time series data
    
    Returns:
        float: Kurtosis
    """
    return float(kurtosis(raw_data))

def spectral_entropy(psd_data: np.ndarray) -> float:
    """
    Calculate spectral entropy from PSD data.
    
    Args:
        psd_data: 1D array of PSD values
    
    Returns:
        float: Spectral entropy
    
    # ! NA values are possible especially across bands. not sure why.
    """
    # Normalize PSD to create a probability distribution
    psd_norm = psd_data / np.sum(psd_data)
    
    # Avoid log(0) by adding small epsilon
    epsilon = 1e-10
    psd_norm = psd_norm + epsilon
    
    # Calculate entropy
    entropy = -np.sum(psd_norm * np.log2(psd_norm))
    
    return float(entropy)

# Future implementation:
# Spectral Entropy(psd_data: np.ndarray)

from typing import Callable, Union

# Feature function mapping
FEATURE_FUNCTIONS: dict[str, Callable[..., Union[float, np.ndarray]]] = {
    'band_power': band_power,
    'energy': energy,
    'mean': mean_value,
    'std': std_value,
    'variance': variance_value,
    'rms': rms_value,
    'hjorth_mobility': hjorth_mobility,
    'hjorth_complexity': hjorth_complexity,
    'skewness': skewness_value,
    'kurtosis': kurtosis_value,
    'spectral_entropy': spectral_entropy
}