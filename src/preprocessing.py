"""
MSME Data Preprocessing Pipeline
-------------------------------
Provides robust validation, cleaning, and Scikit-Learn preprocessing transformers.
Ensures zero data leakage between training and evaluation splits.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any, List

from src.config import (
    ALL_INPUT_FEATURES, 
    TARGET_COLUMN, 
    PREPROCESSING_PATH, 
    REVERSE_RISK_MAP, 
    RISK_MAP
)
from src.feature_engineering import add_financial_features

def validate_raw_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates and cleans input DataFrame: remove duplicates, enforce non-negative values.
    """
    df = df.copy()
    df = df.drop_duplicates()
    
    # Ensure logical numeric bounds
    non_negative_cols = [
        "business_age", "annual_revenue", "annual_expenses", 
        "existing_debt", "requested_loan_amount", "num_employees",
        "credit_history_months", "previous_defaults", "credit_utilization_ratio"
    ]
    for col in non_negative_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: max(0.0, float(x)) if pd.notnull(x) else x)
            
    if "repayment_history_score" in df.columns:
        df["repayment_history_score"] = df["repayment_history_score"].apply(
            lambda x: np.clip(float(x), 0.0, 100.0) if pd.notnull(x) else x
        )
        
    return df

def build_preprocessing_pipeline(feature_names: List[str] = ALL_INPUT_FEATURES) -> ColumnTransformer:
    """
    Creates an scikit-learn ColumnTransformer with median imputation and RobustScaler for numerical features.
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, feature_names)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_data_for_training(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Validates, applies feature engineering, and splits into X and y.
    """
    df_clean = validate_raw_inputs(df)
    df_feat = add_financial_features(df_clean)
    
    X = df_feat[ALL_INPUT_FEATURES].copy()
    y_str = df_feat[TARGET_COLUMN].copy()
    
    # Convert string targets ("LOW", "MEDIUM", "HIGH") to integer indices (0, 1, 2)
    y = y_str.map(REVERSE_RISK_MAP).astype(int)
    
    return X, y

def save_preprocessor(preprocessor: ColumnTransformer, filepath: Path = PREPROCESSING_PATH) -> None:
    joblib.dump(preprocessor, filepath)

def load_preprocessor(filepath: Path = PREPROCESSING_PATH) -> ColumnTransformer:
    return joblib.load(filepath)
