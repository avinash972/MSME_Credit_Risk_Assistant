"""
Financial Health Score Module
-----------------------------
Computes a transparent, deterministic 0-100 Financial Health Index across 5 key pillars:
1. Debt Management (25 points)
2. Cash Flow & Liquidity (25 points)
3. Profitability & Margins (20 points)
4. Repayment History & Defaults (20 points)
5. Business Stability (10 points)

This score is independent of the machine learning model prediction and provides an intuitive financial standard.
"""

from typing import Dict, Any, Tuple

def calculate_financial_health_score(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculates 0-100 Financial Health Score with pillar-by-pillar score breakdown.
    
    Args:
        data: Dict containing business raw/engineered financial fields.
        
    Returns:
        Dict with total_score, pillar scores, grade, and feedback comments.
    """
    rev = max(float(data.get("annual_revenue", 1.0)), 1.0)
    exp = float(data.get("annual_expenses", 0.0))
    debt = max(float(data.get("existing_debt", 0.0)), 0.0)
    loan = max(float(data.get("requested_loan_amount", 1.0)), 1.0)
    cash_flow_m = float(data.get("monthly_cash_flow", 0.0))
    age = float(data.get("business_age", 1.0))
    defaults = int(data.get("previous_defaults", 0))
    repay_score = float(data.get("repayment_history_score", 100.0))
    util_ratio = float(data.get("credit_utilization_ratio", 0.3))
    
    dti = debt / rev
    profit_margin = (rev - exp) / rev
    cash_flow_annual = cash_flow_m * 12.0
    cf_to_loan = cash_flow_annual / loan
    
    # 1. Debt Management Pillar (Max 25 pts)
    if dti <= 0.2:
        debt_pts = 25.0
    elif dti <= 0.5:
        debt_pts = 20.0 - (dti - 0.2) * 25.0 # 20 down to 12.5
    elif dti <= 1.0:
        debt_pts = 12.5 - (dti - 0.5) * 15.0 # 12.5 down to 5.0
    else:
        debt_pts = max(0.0, 5.0 - (dti - 1.0) * 5.0)
        
    # Penalty for extreme credit utilization (> 80%)
    if util_ratio > 0.8:
        debt_pts = max(0.0, debt_pts - 5.0)
        
    # 2. Cash Flow & Liquidity Pillar (Max 25 pts)
    if cf_to_loan >= 1.5:
        cf_pts = 25.0
    elif cf_to_loan >= 1.0:
        cf_pts = 20.0 + (cf_to_loan - 1.0) * 10.0
    elif cf_to_loan >= 0.5:
        cf_pts = 10.0 + (cf_to_loan - 0.5) * 20.0
    elif cf_to_loan > 0.0:
        cf_pts = cf_to_loan * 20.0
    else:
        cf_pts = 0.0 # Negative cash flow
        
    # 3. Profitability & Margins Pillar (Max 20 pts)
    if profit_margin >= 0.25:
        prof_pts = 20.0
    elif profit_margin >= 0.10:
        prof_pts = 12.0 + (profit_margin - 0.10) * 53.3
    elif profit_margin >= 0.0:
        prof_pts = profit_margin * 120.0
    else:
        prof_pts = max(0.0, 5.0 + profit_margin * 20.0) # Operating at loss
        
    # 4. Repayment History & Defaults Pillar (Max 20 pts)
    base_repay_pts = (repay_score / 100.0) * 15.0
    default_penalty = defaults * 4.0
    repay_pts = max(0.0, base_repay_pts + 5.0 - default_penalty)
    repay_pts = min(20.0, repay_pts)
    
    # 5. Business Stability Pillar (Max 10 pts)
    if age >= 10:
        stab_pts = 10.0
    elif age >= 5:
        stab_pts = 7.0 + (age - 5) * 0.6
    elif age >= 2:
        stab_pts = 4.0 + (age - 2) * 1.0
    else:
        stab_pts = max(1.0, age * 2.0)
        
    total_score = round(debt_pts + cf_pts + prof_pts + repay_pts + stab_pts, 1)
    total_score = max(0.0, min(100.0, total_score))
    
    if total_score >= 80.0:
        grade = "EXCELLENT"
        category = "Strong Financial Health"
    elif total_score >= 65.0:
        grade = "GOOD"
        category = "Moderate Financial Health"
    elif total_score >= 50.0:
        grade = "FAIR"
        category = "Satisfactory Financial Health"
    else:
        grade = "POOR"
        category = "Vulnerable Financial Health"
        
    pillars = {
        "debt_management": round(debt_pts, 1),
        "cash_flow_liquidity": round(cf_pts, 1),
        "profitability": round(prof_pts, 1),
        "repayment_history": round(repay_pts, 1),
        "business_stability": round(stab_pts, 1)
    }
    
    return {
        "total_score": total_score,
        "grade": grade,
        "category": category,
        "pillars": pillars
    }
