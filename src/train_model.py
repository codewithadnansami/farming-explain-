"""
Model training and evaluation module for FarmExplain.
Trains a genuine RandomForestClassifier on the Crop Recommendation dataset,
evaluates on held-out test data, builds the SHAP TreeExplainer, and saves artifacts with Joblib.
"""

from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import shap

from src.data_loader import load_dataset
from src.preprocessing import prepare_train_test_data, FEATURE_NAMES

MODEL_PATH = Path("models/crop_model.joblib")


def train_and_evaluate_model(
    data_path: str = "data/crop_recommendation.csv",
    save_path: str = "models/crop_model.joblib",
    n_estimators: int = 100,
    random_state: int = 42
) -> Dict[str, Any]:
    """Train RandomForest model, compute full test metrics, build TreeExplainer, and persist."""
    print("Loading crop recommendation dataset...")
    df = load_dataset(data_path)
    X_train, X_test, y_train, y_test = prepare_train_test_data(
        df, test_size=0.2, random_state=random_state
    )

    print(f"Training set: {len(X_train)} samples | Test set: {len(X_test)} samples")
    print(f"Number of crop classes: {df['label'].nunique()}")

    # Train Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=16,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # Evaluate on held-out test set
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro', zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )

    conf_mat = confusion_matrix(y_test, y_pred, labels=rf.classes_)
    class_rep = classification_report(y_test, y_pred, labels=rf.classes_, output_dict=True, zero_division=0)

    # Calculate global feature importances (Gini impurity)
    gini_importances = dict(zip(FEATURE_NAMES, rf.feature_importances_))

    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(f"Macro F1-Score: {f1_macro:.4f}")
    print(f"Weighted F1-Score: {f1_weighted:.4f}")

    # Build SHAP TreeExplainer
    print("Building SHAP TreeExplainer for multi-class tree model...")
    explainer = shap.TreeExplainer(rf)

    # Sample background for global SHAP importance
    # Use stratified sample of test set for fast global calculations
    shap_sample = X_test.sample(n=min(110, len(X_test)), random_state=random_state)
    shap_sample_values = explainer.shap_values(shap_sample) # (N, features, classes)

    # Mean absolute SHAP per feature across all classes
    if isinstance(shap_sample_values, list):
        # Old shap list format
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_sample_values], axis=0)
    else:
        # Array format (N, features, classes)
        mean_abs_shap = np.mean(np.abs(shap_sample_values), axis=(0, 2))

    global_shap_importance = dict(zip(FEATURE_NAMES, [float(v) for v in mean_abs_shap]))

    artifacts = {
        'model': rf,
        'classes': rf.classes_.tolist(),
        'feature_names': FEATURE_NAMES,
        'explainer': explainer,
        'metrics': {
            'accuracy': float(acc),
            'precision_macro': float(prec_macro),
            'recall_macro': float(rec_macro),
            'f1_macro': float(f1_macro),
            'precision_weighted': float(prec_weighted),
            'recall_weighted': float(rec_weighted),
            'f1_weighted': float(f1_weighted),
            'confusion_matrix': conf_mat.tolist(),
            'classification_report': class_rep,
            'gini_importance': gini_importances,
            'global_shap_importance': global_shap_importance,
            'test_sample_count': int(len(X_test)),
            'train_sample_count': int(len(X_train)),
        },
        'test_data': {
            'X_test': X_test.to_dict(orient='records'),
            'y_test': y_test.tolist(),
        },
        'metadata': {
            'created_at': datetime.utcnow().isoformat(),
            'dataset_rows': len(df),
            'dataset_features': len(FEATURE_NAMES),
            'n_estimators': n_estimators,
            'random_state': random_state,
        }
    }

    # Ensure parent directory exists
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, save_path)
    print(f"Model and artifacts successfully saved to {save_path}")

    return artifacts


def load_model_artifacts(model_path: str = "models/crop_model.joblib") -> Dict[str, Any]:
    """Load persisted model, explainer, and evaluation metrics."""
    path = Path(model_path)
    if not path.exists():
        print(f"Artifact not found at {path}, training now...")
        return train_and_evaluate_model(save_path=model_path)
    return joblib.load(path)


if __name__ == "__main__":
    train_and_evaluate_model()
