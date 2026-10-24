"""
What-If / Scenario Analysis Engine
----------------------------------
Simulates the impact of hypothetical financial parameter changes (e.g. debt reduction, revenue increase)
by running the modified feature state through the actual pre-trained ML model and Financial Health scoring pipeline.
"""

from typing import Dict, Any, List
import copy
import pandas as pd
import numpy as np

from src.predict import predict_msme_risk
from src.financial_health import calculate_financial_health_score

def run_what_if_scenario(
    original_input: Dict[str, Any],
    modified_params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Runs what-if simulation comparing original baseline assessment vs modified scenario assessment.
    
    Args:
        original_input: Base MSME raw input dict
        modified_params: Dict of parameters changed by user (e.g., {"annual_revenue": 20000000})
        
    Returns:
        Dict comparing predictions, probabilities, health scores, and key changes.
    """
    # 1. Baseline Run
    baseline_pred = predict_msme_risk(original_input)
    baseline_health = calculate_financial_health_score(original_input)
    
    # 2. Scenario Run with modified parameters
    scenario_input = copy.deepcopy(original_input)
    scenario_input.update(modified_params)
    
    scenario_pred = predict_msme_risk(scenario_input)
    scenario_health = calculate_financial_health_score(scenario_input)
    
    # 3. Calculate Deltas
    prob_deltas = {}
    for cat in ["LOW", "MEDIUM", "HIGH"]:
        p_base = baseline_pred["probabilities"].get(cat, 0.0)
        p_scen = scenario_pred["probabilities"].get(cat, 0.0)
        prob_deltas[cat] = round(p_scen - p_base, 2)
        
    health_delta = round(scenario_health["total_score"] - baseline_health["total_score"], 1)
    
    param_changes = []
    for k, v in modified_params.items():
        if k in original_input and original_input[k] != v:
            param_changes.append({
                "feature": k,
                "original_value": original_input[k],
                "scenario_value": v
            })
            
    return {
        "original": {
            "risk_category": baseline_pred["risk_category"],
            "probabilities": baseline_pred["probabilities"],
            "financial_health_score": baseline_health["total_score"],
            "financial_health_grade": baseline_health["grade"],
            "engineered_features": baseline_pred["engineered_features"]
        },
        "scenario": {
            "risk_category": scenario_pred["risk_category"],
            "probabilities": scenario_pred["probabilities"],
            "financial_health_score": scenario_health["total_score"],
            "financial_health_grade": scenario_health["grade"],
            "engineered_features": scenario_pred["engineered_features"]
        },
        "deltas": {
            "probability_changes": prob_deltas,
            "financial_health_delta": health_delta,
            "risk_changed": baseline_pred["risk_category"] != scenario_pred["risk_category"]
        },
        "parameter_changes": param_changes
    }
