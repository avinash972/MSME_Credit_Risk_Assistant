"""
Model Training and Selection Pipeline
-------------------------------------
Trains multiple machine learning classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost)
under various imbalance handling strategies (None, SMOTE, ADASYN) using Stratified K-Fold Cross Validation.
Selects the best performing model based on empirical validation performance and exports final model artifacts.
"""

import sys
import os
import json
import joblib
from pathlib import Path

# Ensure project root is on Python path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except Exception as e:
    HAS_XGBOOST = False

from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import (
    SYNTHETIC_DATASET_PATH,
    MODEL_PATH,
    PREPROCESSING_PATH,
    METADATA_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    CV_FOLDS,
    ALL_INPUT_FEATURES,
    RISK_MAP
)
from src.preprocessing import (
    prepare_data_for_training,
    build_preprocessing_pipeline,
    save_preprocessor
)
from src.imbalance import apply_resampling
from src.evaluate import evaluate_classification_model

def get_candidate_models():
    """
    Returns candidate classifiers.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=RANDOM_SEED)
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=RANDOM_SEED, eval_metric='mlogloss')
    else:
        print("Notice: XGBoost unavailable due to missing system OpenMP dependency (libomp). Comparing Logistic Regression, Decision Tree, and Random Forest.")
    return models

def train_and_evaluate_all():
    """
    Main training workflow executing train/test split, cross-validation, model comparison, selection & saving.
    """
    print("Reading dataset for training...")
    df_raw = pd.read_csv(SYNTHETIC_DATASET_PATH)
    X, y = prepare_data_for_training(df_raw)
    
    # 1. Stratified Train/Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    
    print(f"Dataset split: Train={X_train.shape[0]} samples, Test={X_test.shape[0]} samples")
    
    # 2. Fit preprocessing transformer strictly on training features
    preprocessor = build_preprocessing_pipeline(ALL_INPUT_FEATURES)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    save_preprocessor(preprocessor, PREPROCESSING_PATH)
    print(f"Preprocessing pipeline fitted and saved to {PREPROCESSING_PATH}")
    
    # 3. Model Comparison Matrix with Cross-Validation
    candidate_models = get_candidate_models()
    resampling_methods = ["none", "smote", "adasyn"]
    
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    comparison_results = []
    
    print("\n--- Starting Model & Resampling Strategy Comparison ---")
    
    best_candidate_name = None
    best_resample_method = None
    best_candidate_model = None
    highest_cv_f1 = -1.0
    
    for model_name, clf in candidate_models.items():
        for method in resampling_methods:
            cv_scores_f1 = []
            cv_scores_acc = []
            cv_scores_recall = []
            
            for train_idx, val_idx in skf.split(X_train_trans, y_train):
                X_tr_fold, X_val_fold = X_train_trans[train_idx], X_train_trans[val_idx]
                y_tr_fold, y_val_fold = y_train.iloc[train_idx].values, y_train.iloc[val_idx].values
                
                # Apply resampling strictly to training fold
                X_tr_res, y_tr_res = apply_resampling(X_tr_fold, y_tr_fold, method=method)
                
                # Clone/fit model instance
                clf_clone = clone(clf)
                clf_clone.fit(X_tr_res, y_tr_res)
                
                preds = clf_clone.predict(X_val_fold)
                eval_val = evaluate_classification_model(y_val_fold, preds)
                
                cv_scores_f1.append(eval_val["f1_macro"])
                cv_scores_acc.append(eval_val["accuracy"])
                cv_scores_recall.append(eval_val["recall_macro"])
                
            mean_f1 = float(np.mean(cv_scores_f1))
            mean_acc = float(np.mean(cv_scores_acc))
            mean_rec = float(np.mean(cv_scores_recall))
            
            row = {
                "Model": model_name,
                "Resampling": method.upper(),
                "CV_F1_Macro": round(mean_f1, 4),
                "CV_Accuracy": round(mean_acc, 4),
                "CV_Recall_Macro": round(mean_rec, 4)
            }
            comparison_results.append(row)
            print(f"[{model_name} + {method.upper()}] -> CV F1-Macro: {mean_f1:.4f}, Accuracy: {mean_acc:.4f}")
            
            if mean_f1 > highest_cv_f1:
                highest_cv_f1 = mean_f1
                best_candidate_name = model_name
                best_resample_method = method
                best_candidate_model = clf
                
    comparison_df = pd.DataFrame(comparison_results)
    print("\nModel Comparison Summary Table:")
    print(comparison_df.to_string(index=False))
    
    print(f"\nSelected Best Pipeline: {best_candidate_name} with Resampling={best_resample_method.upper()} (CV F1: {highest_cv_f1:.4f})")
    
    # 4. Train Final Model on full Training Set with selected resampling
    X_train_res, y_train_res = apply_resampling(X_train_trans, y_train.values, method=best_resample_method)
    
    final_model = clone(best_candidate_model)
    final_model.fit(X_train_res, y_train_res)
    
    # 5. Evaluate on Unbiased Test Set
    test_preds = final_model.predict(X_test_trans)
    test_proba = final_model.predict_proba(X_test_trans)
    
    test_metrics = evaluate_classification_model(y_test.values, test_preds, y_proba=test_proba)
    print("\n--- Final Test Set Evaluation Results ---")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1-Macro: {test_metrics['f1_macro']:.4f}")
    print(f"Test Precision-Macro: {test_metrics['precision_macro']:.4f}")
    print(f"Test Recall-Macro: {test_metrics['recall_macro']:.4f}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc_macro']}")
    print("Class-wise performance:")
    print(json.dumps(test_metrics['class_metrics'], indent=2))
    
    # Save final model
    joblib.dump(final_model, MODEL_PATH)
    print(f"\nFinal model saved to {MODEL_PATH}")
    
    # 6. Save Model Metadata
    metadata = {
        "model_name": best_candidate_name,
        "resampling_strategy": best_resample_method.upper(),
        "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": RANDOM_SEED,
        "num_train_samples": int(X_train.shape[0]),
        "num_test_samples": int(X_test.shape[0]),
        "features": ALL_INPUT_FEATURES,
        "test_metrics": test_metrics,
        "comparison_table": comparison_results,
        "version": "1.0.0"
    }
    
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata saved to {METADATA_PATH}")

if __name__ == "__main__":
    train_and_evaluate_all()
