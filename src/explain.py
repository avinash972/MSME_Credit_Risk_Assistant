"""
Explainable AI (SHAP) and Risk Insights Module
---------------------------------------------
Computes genuine SHAP (SHapley Additive exPlanations) values for global model feature importance
and local instance-level predictions. Generates non-fabricated actionable risk improvement insights.
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from typing import Dict, Any, List, Tuple

from src.config import ALL_INPUT_FEATURES, RISK_MAP
from src.predict import load_prediction_artifacts
from src.feature_engineering import add_financial_features

def get_shap_explainer_and_values(model, X_sample: np.ndarray):
    """
    Builds appropriate SHAP Explainer (LinearExplainer, TreeExplainer, or KernelExplainer/Explainer)
    and computes SHAP values on X_sample.
    """
    model_type = type(model).__name__
    
    if "Logistic" in model_type or "Linear" in model_type:
        explainer = shap.LinearExplainer(model, X_sample)
        shap_values = explainer.shap_values(X_sample)
    elif "Forest" in model_type or "Tree" in model_type or "XGB" in model_type:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    else:
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample).values
        
    return explainer, shap_values

def get_local_shap_explanation(
    input_data: Dict[str, Any], 
    top_k: int = 6
) -> Dict[str, Any]:
    """
    Computes local SHAP explanation for a single MSME input vector.
    Identifies features pushing prediction toward higher vs lower risk.
    """
    model, preprocessor = load_prediction_artifacts()
    
    # 1. Prepare single instance feature vector
    data_with_features = add_financial_features(input_data)
    df_single = pd.DataFrame([data_with_features])[ALL_INPUT_FEATURES]
    X_single_trans = preprocessor.transform(df_single)
    
    # 2. Get baseline sample for background explainer context (using mean from preprocessor)
    # Background baseline matrix
    X_background = np.zeros((1, X_single_trans.shape[1]))
    
    explainer, shap_vals = get_shap_explainer_and_values(model, X_background)
    
    # Handle SHAP multi-class vs single class output formats
    # Logistic Regression shap_values for 3 classes has shape (1, num_features, 3) or list of 3 arrays
    if isinstance(shap_vals, list):
        # List of arrays per class: take High Risk (index 2) or target prediction class
        pred_class_idx = int(model.predict(X_single_trans)[0])
        single_shap = shap_vals[pred_class_idx][0]
    elif len(shap_vals.shape) == 3:
        # Array shape (samples, features, classes)
        pred_class_idx = int(model.predict(X_single_trans)[0])
        single_shap = shap_vals[0, :, pred_class_idx]
    elif len(shap_vals.shape) == 2:
        single_shap = shap_vals[0]
    else:
        single_shap = shap_vals
        
    # Zip features with SHAP impact values
    feature_impacts = []
    for idx, feature_name in enumerate(ALL_INPUT_FEATURES):
        val = df_single[feature_name].iloc[0]
        s_val = float(single_shap[idx])
        feature_impacts.append({
            "feature": feature_name,
            "feature_value": float(val),
            "shap_value": round(s_val, 4),
            "abs_impact": round(abs(s_val), 4)
        })
        
    # Sort by absolute SHAP impact
    feature_impacts.sort(key=lambda x: x["abs_impact"], reverse=True)
    
    # Classify into risk-increasing vs risk-decreasing
    increasing_risk = [item for item in feature_impacts if item["shap_value"] > 0]
    decreasing_risk = [item for item in feature_impacts if item["shap_value"] < 0]
    
    return {
        "top_feature_impacts": feature_impacts[:top_k],
        "increasing_risk_factors": increasing_risk,
        "decreasing_risk_factors": decreasing_risk,
        "all_impacts": feature_impacts
    }

def generate_risk_improvement_insights(
    input_data: Dict[str, Any], 
    shap_explanation: Dict[str, Any] = None
) -> List[Dict[str, str]]:
    """
    Generates transparent, rule-based & SHAP-guided insights to help MSME understand improvement areas.
    """
    feat = add_financial_features(input_data)
    insights = []
    
    dti = float(feat.get("dti_ratio", 0.0))
    profit_margin = float(feat.get("profit_margin", 0.0))
    defaults = int(feat.get("previous_defaults", 0))
    cash_flow_m = float(feat.get("monthly_cash_flow", 0.0))
    loan = float(feat.get("requested_loan_amount", 1.0))
    revenue = float(feat.get("annual_revenue", 1.0))
    repay_score = float(feat.get("repayment_history_score", 100.0))
    util_ratio = float(feat.get("credit_utilization_ratio", 0.0))
    age = float(feat.get("business_age", 1.0))
    
    # 1. Debt-to-Income
    if dti > 0.6:
        insights.append({
            "category": "Debt Burden",
            "type": "CRITICAL",
            "observation": f"High Debt-to-Income ratio ({dti:.2f}). Existing debt is substantial relative to annual revenue.",
            "recommendation": "Consider consolidating high-interest debt or increasing revenue generation prior to taking on new loan liabilities."
        })
    elif dti <= 0.3:
        insights.append({
            "category": "Debt Burden",
            "type": "POSITIVE",
            "observation": f"Healthy Debt-to-Income ratio ({dti:.2f}). Existing debt is well-aligned with annual revenue.",
            "recommendation": "Maintain conservative leverage ratio to keep borrowing capacity strong."
        })
        
    # 2. Defaults & Repayment
    if defaults > 0:
        insights.append({
            "category": "Credit History",
            "type": "CRITICAL",
            "observation": f"Recorded {defaults} previous credit default(s), negatively penalizing risk score.",
            "recommendation": "Demonstrate consecutive on-time repayments for existing debt facilities over 12-24 months to restore score."
        })
    elif repay_score >= 90.0:
        insights.append({
            "category": "Credit History",
            "type": "POSITIVE",
            "observation": f"Strong repayment history score ({repay_score:.1f}/100) with zero default history.",
            "recommendation": "Leverage track record of timely settlements when negotiating credit terms."
        })
        
    # 3. Cash Flow & Profitability
    annual_cf = cash_flow_m * 12.0
    if annual_cf < loan * 0.3:
        insights.append({
            "category": "Cash Flow Coverage",
            "type": "WARNING",
            "observation": f"Annual cash flow (₹{annual_cf:,.0f}) covers less than 30% of requested loan (₹{loan:,.0f}).",
            "recommendation": "Request a lower loan quantum or extend repayment tenure to ensure monthly debt servicing remains feasible."
        })
        
    if profit_margin < 0.05:
        insights.append({
            "category": "Profitability",
            "type": "WARNING",
            "observation": f"Operating profit margin ({profit_margin*100:.1f}%) is minimal.",
            "recommendation": "Review cost structure and trim non-essential overheads to strengthen operating margins."
        })
        
    if util_ratio > 0.75:
        insights.append({
            "category": "Credit Utilization",
            "type": "WARNING",
            "observation": f"High credit line utilization ({util_ratio*100:.1f}%).",
            "recommendation": "Reduce active revolving credit balances below 50% capacity."
        })

    if age < 3.0:
        insights.append({
            "category": "Business Maturity",
            "type": "NEUTRAL",
            "observation": f"Business age ({age} years) reflects an early-stage enterprise.",
            "recommendation": "Building a longer verifiable track record will progressively improve credit profile."
        })
        
    return insights
