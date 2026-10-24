"""
Class Imbalance Handling Module
-------------------------------
Provides utilities to integrate SMOTE and ADASYN oversampling techniques safely within training pipelines.
Ensures resampling is strictly confined to training data.
"""

from imblearn.over_sampling import SMOTE, ADASYN
from typing import Tuple, Optional
import numpy as np
import pandas as pd
from src.config import RANDOM_SEED

def apply_resampling(X_train: np.ndarray, y_train: np.ndarray, method: str = "smote") -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies resampling (SMOTE or ADASYN) strictly on training data arrays.
    
    Args:
        X_train: Training features array
        y_train: Training target array
        method: "smote", "adasyn", or "none"
        
    Returns:
        X_resampled, y_resampled
    """
    method = str(method).lower().strip()
    
    if method == "smote":
        sampler = SMOTE(random_state=RANDOM_SEED)
        return sampler.fit_resample(X_train, y_train)
    elif method == "adasyn":
        sampler = ADASYN(random_state=RANDOM_SEED)
        return sampler.fit_resample(X_train, y_train)
    elif method == "none" or method is None:
        return X_train, y_train
    else:
        raise ValueError(f"Unknown resampling method '{method}'. Supported methods: 'none', 'smote', 'adasyn'")
