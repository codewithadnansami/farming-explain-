"""
Prediction module for FarmExplain.
Handles model inference, multi-class probabilities, alternative rankings, and input validation.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

from src.train_model import load_model_artifacts
from src.preprocessing import FEATURE_NAMES, validate_input_features


def predict_crop(
    inputs: Dict[str, float],
    top_n: int = 5,
    artifacts: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Run machine learning inference on user soil and weather parameters.

    Returns:
        dict: {
            'success': bool,
            'top_crop': str,
            'confidence': float, # Model posterior class probability
            'rankings': List[Dict[str, Any]], # Top N candidate crops
            'inputs': Dict[str, float],
            'errors': List[str]
        }
    """
    is_valid, errors = validate_input_features(inputs)
    if not is_valid:
        return {
            'success': False,
            'errors': errors,
            'top_crop': None,
            'confidence': 0.0,
            'rankings': [],
            'inputs': inputs
        }

    if artifacts is None:
        artifacts = load_model_artifacts()

    model = artifacts['model']
    classes = artifacts['classes']

    # Format input into single-row DataFrame with strict column order
    input_df = pd.DataFrame([inputs])[FEATURE_NAMES]

    # Predict probabilities across all classes
    probabilities = model.predict_proba(input_df)[0]

    # Sort classes by probability descending
    sorted_indices = np.argsort(probabilities)[::-1]

    rankings = []
    for idx in sorted_indices[:top_n]:
        crop_label = classes[idx]
        prob = float(probabilities[idx])
        rankings.append({
            'crop': crop_label,
            'score': prob, # Class probability score
            'class_index': int(idx),
        })

    top_prediction = rankings[0]

    return {
        'success': True,
        'errors': [],
        'top_crop': top_prediction['crop'],
        'confidence': top_prediction['score'],
        'class_index': top_prediction['class_index'],
        'rankings': rankings,
        'inputs': inputs,
        'all_probabilities': {classes[i]: float(probabilities[i]) for i in range(len(classes))}
    }
