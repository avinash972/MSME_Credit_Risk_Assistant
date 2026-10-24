"""
Synthetic MSME Credit Risk Dataset Generator
--------------------------------------------
Generates realistic synthetic financial and operational data for Micro, Small, and Medium Enterprises (MSMEs).
All data generated is strictly synthetic, generated for academic research and decision-support modeling.

Risk Logic Assumptions:
1. High debt-to-income, low cash flow, recent defaults, and high credit utilization increase risk.
2. Long business history, strong profit margins, high repayment score, and stable cash flow reduce risk.
3. Added controlled noise to reflect real-world financial heterogeneity and avoid unrealistic 100% accuracy.
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from src.config import SYNTHETIC_DATASET_PATH, RANDOM_SEED

def generate_msme_dataset(n_samples: int = 1500, random_seed: int = RANDOM_SEED) -> pd.DataFrame:
    np.random.seed(random_seed)
    
    # 1. Base business characteristics
    business_age = np.random.randint(1, 30, size=n_samples) # 1 to 30 years
    num_employees = np.random.randint(2, 200, size=n_samples)
    
    # 2. Revenue generation (Log-normal distribution for realistic MSME skew)
    # Revenue ranges roughly from ₹10 Lakhs (1,000,000) to ₹10 Crores (100,000,000)
    annual_revenue = np.exp(np.random.normal(loc=15.5, scale=0.8, size=n_samples))
    annual_revenue = np.clip(annual_revenue, 1_000_000, 100_000_000)
    
    # 3. Expenses (60% to 98% of revenue with normal variation)
    expense_ratio = np.random.normal(loc=0.78, scale=0.10, size=n_samples)
    expense_ratio = np.clip(expense_ratio, 0.50, 1.05)
    annual_expenses = annual_revenue * expense_ratio
    
    # 4. Debt & Requested Loan Amount
    # Debt ratio ranges from 0 to 1.5 of annual revenue
    debt_ratio = np.random.exponential(scale=0.35, size=n_samples)
    debt_ratio = np.clip(debt_ratio, 0.0, 2.0)
    existing_debt = annual_revenue * debt_ratio
    
    # Requested loan amount: usually 10% to 50% of annual revenue
    loan_to_rev = np.random.uniform(0.05, 0.60, size=n_samples)
    requested_loan_amount = annual_revenue * loan_to_rev
    
    # 5. Monthly Cash Flow (roughly (Revenue - Expenses) / 12 + noise)
    net_monthly = (annual_revenue - annual_expenses) / 12.0
    cash_flow_noise = np.random.normal(loc=0, scale=np.maximum(10000, np.abs(net_monthly)*0.2), size=n_samples)
    monthly_cash_flow = net_monthly + cash_flow_noise
    
    # 6. Credit Bureau & Repayment Indicators
    credit_history_months = np.clip(business_age * 12 - np.random.randint(0, 24, size=n_samples), 6, 360)
    
    # Previous defaults (0, 1, 2, 3+)
    def_probs = [0.75, 0.15, 0.07, 0.03]
    previous_defaults = np.random.choice([0, 1, 2, 3], size=n_samples, p=def_probs)
    
    # Repayment history score (0 to 100)
    base_repayment = 95.0 - (previous_defaults * 22.0) + np.random.normal(0, 5, size=n_samples)
    repayment_history_score = np.clip(base_repayment, 20.0, 100.0)
    
    # Credit utilization ratio (0.1 to 0.98)
    credit_utilization_ratio = np.random.beta(a=2, b=3, size=n_samples)
    credit_utilization_ratio = np.clip(credit_utilization_ratio, 0.05, 0.98)
    
    # 7. Calculate synthetic Risk Score to assign realistic target labels
    # Normalized risk factors:
    dti = existing_debt / np.maximum(annual_revenue, 1.0)
    profit_margin = (annual_revenue - annual_expenses) / np.maximum(annual_revenue, 1.0)
    loan_income = requested_loan_amount / np.maximum(annual_revenue, 1.0)
    
    # Synthetic risk formula (higher = higher credit risk)
    risk_score = (
        + 2.5 * dti
        + 1.8 * loan_income
        + 2.0 * (1.0 - (repayment_history_score / 100.0))
        + 1.5 * credit_utilization_ratio
        + 1.2 * previous_defaults
        - 1.5 * profit_margin
        - 0.5 * np.log1p(business_age)
        + np.random.normal(0, 0.35, size=n_samples) # Realistic noise
    )
    
    # Percentiles for target split (e.g. ~58% Low, ~27% Medium, ~15% High Risk)
    p58 = np.percentile(risk_score, 58)
    p85 = np.percentile(risk_score, 85)
    
    risk_categories = []
    for score in risk_score:
        if score < p58:
            risk_categories.append("LOW")
        elif score < p85:
            risk_categories.append("MEDIUM")
        else:
            risk_categories.append("HIGH")
            
    df = pd.DataFrame({
        "business_age": np.round(business_age, 1),
        "annual_revenue": np.round(annual_revenue, 2),
        "annual_expenses": np.round(annual_expenses, 2),
        "existing_debt": np.round(existing_debt, 2),
        "requested_loan_amount": np.round(requested_loan_amount, 2),
        "monthly_cash_flow": np.round(monthly_cash_flow, 2),
        "num_employees": num_employees,
        "credit_history_months": credit_history_months,
        "previous_defaults": previous_defaults,
        "repayment_history_score": np.round(repayment_history_score, 1),
        "credit_utilization_ratio": np.round(credit_utilization_ratio, 3),
        "risk_category": risk_categories
    })
    
    return df

if __name__ == "__main__":
    print(f"Generating MSME synthetic dataset at {SYNTHETIC_DATASET_PATH}...")
    df = generate_msme_dataset()
    SYNTHETIC_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SYNTHETIC_DATASET_PATH, index=False)
    print(f"Dataset successfully created! Shape: {df.shape}")
    print("Class distribution:")
    print(df["risk_category"].value_counts(normalize=True))
