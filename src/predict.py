"""
Inference Engine and Prediction Pipeline
----------------------------------------
Loads pre-trained model and preprocessing transformers to generate risk predictions
and calibrated probability distributions for input MSME feature vectors.
"""

import sys
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure project root is in sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_PATH, PREPROCESSING_PATH, RISK_MAP, ALL_INPUT_FEATURES
from src.feature_engineering import add_financial_features
from src.preprocessing import validate_raw_inputs, load_preprocessor

def load_prediction_artifacts(model_path: Path = MODEL_PATH, preproc_path: Path = PREPROCESSING_PATH):
    """
    Loads fitted preprocessing pipeline and trained model.
    """
    if not model_path.exists() or not preproc_path.exists():
        raise FileNotFoundError("Model artifacts missing. Run `python src/train.py` first.")
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(preproc_path)
    return model, preprocessor

def predict_msme_risk(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates risk prediction, calibrated probabilities, and engineered features for a single MSME input dictionary.
    
    Args:
        input_data: Dict containing raw inputs (business_age, annual_revenue, existing_debt, etc.)
        
    Returns:
        Dict containing risk_category, probabilities (LOW, MEDIUM, HIGH), engineered_features, processed_array.
    """
    model, preprocessor = load_prediction_artifacts()
    
    # 1. Feature Engineering
    data_with_features = add_financial_features(input_data)
    
    # 2. DataFrame formatting & feature ordering
    df_input = pd.DataFrame([data_with_features])
    df_clean = validate_raw_inputs(df_input)
    X_features = df_clean[ALL_INPUT_FEATURES]
    
    # 3. Transform using saved preprocessor
    X_trans = preprocessor.transform(X_features)
    
    # 4. Predict class and probabilities
    pred_idx = int(model.predict(X_trans)[0])
    risk_category = RISK_MAP[pred_idx]
    
    probabilities = {}
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X_trans)[0]
        for idx, prob in enumerate(probas):
            probabilities[RISK_MAP[idx]] = float(np.round(prob * 100.0, 2))
    else:
        # Default fallback if probability not supported
        for idx in RISK_MAP:
            probabilities[RISK_MAP[idx]] = 100.0 if idx == pred_idx else 0.0

    return {
        "risk_category": risk_category,
        "risk_index": pred_idx,
        "probabilities": probabilities,
        "engineered_features": data_with_features,
        "processed_array": X_trans,
        "feature_names": ALL_INPUT_FEATURES
    }
