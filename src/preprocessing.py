"""
Data preprocessing and feature engineering utilities for FarmExplain.
"""

from typing import Tuple, Dict, Any, List
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_NAMES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']

FEATURE_METADATA = {
    'N': {
        'name': 'Nitrogen',
        'unit': 'kg/ha',
        'min': 0.0,
        'max': 140.0,
        'default': 50.0,
        'step': 1.0,
        'description': 'Essential for leaf growth and green vegetation development.',
        'description_kn': 'ಎಲೆಗಳ ಬೆಳವಣಿಗೆ ಮತ್ತು ಹಸಿರು ಸಸ್ಯವರ್ಗಕ್ಕೆ ಅತ್ಯಗತ್ಯ ಪೋಷಕಾಂಶ.'
    },
    'P': {
        'name': 'Phosphorus',
        'unit': 'kg/ha',
        'min': 5.0,
        'max': 145.0,
        'default': 50.0,
        'step': 1.0,
        'description': 'Crucial for root proliferation, flowering, and seed formation.',
        'description_kn': 'ಬೇರಿನ ಬೆಳವಣಿಗೆ, ಹೂಬಿಡುವಿಕೆ ಮತ್ತು ಬೀಜ ರಚನೆಗೆ ಅಗತ್ಯ.'
    },
    'K': {
        'name': 'Potassium',
        'unit': 'kg/ha',
        'min': 5.0,
        'max': 205.0,
        'default': 50.0,
        'step': 1.0,
        'description': 'Enhances drought resistance, disease tolerance, and crop vigor.',
        'description_kn': 'ಬರ ಸಹಿಷ್ಣುತೆ, ರೋಗ ನಿರೋಧಕತೆ ಮತ್ತು ಕಾಂಡದ ಬಲ ಹೆಚ್ಚಿಸುತ್ತದೆ.'
    },
    'temperature': {
        'name': 'Temperature',
        'unit': '°C',
        'min': 8.0,
        'max': 45.0,
        'default': 25.0,
        'step': 0.5,
        'description': 'Average ambient daily air temperature in the growing field.',
        'description_kn': 'ಹೊಲದ ಸರಾಸರಿ ವಾತಾವರಣದ ಉಷ್ಣಾಂಶ.'
    },
    'humidity': {
        'name': 'Humidity',
        'unit': '%',
        'min': 14.0,
        'max': 100.0,
        'default': 70.0,
        'step': 0.5,
        'description': 'Relative atmospheric moisture percentage in the air.',
        'description_kn': 'ಗಾಳಿಯಲ್ಲಿರುವ ಸಾಪೇಕ್ಷ ಆರ್ದ್ರತೆಯ ಶೇಕಡಾವಾರು ಪ್ರಮಾಣ.'
    },
    'ph': {
        'name': 'Soil pH',
        'unit': 'pH',
        'min': 3.5,
        'max': 9.9,
        'default': 6.5,
        'step': 0.1,
        'description': 'Acidity/alkalinity scale determining soil nutrient availability.',
        'description_kn': 'ಮಣ್ಣಿನ ಆಮ್ಲತೆ ಮತ್ತು ಕ್ಷಾರತೆಯನ್ನು ಅಳೆಯುವ ಮಾಪಕ.'
    },
    'rainfall': {
        'name': 'Rainfall',
        'unit': 'mm',
        'min': 20.0,
        'max': 300.0,
        'default': 120.0,
        'step': 1.0,
        'description': 'Total seasonal precipitation or irrigation equivalent.',
        'description_kn': 'ಕಾಲೋಚಿತ ಸರಾಸರಿ ಮಳೆಯ ಪ್ರಮಾಣ ಅಥವಾ ನೀರಾವರಿ.'
    }
}


def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Splits dataset into stratified training and testing sets."""
    X = df[FEATURE_NAMES]
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def validate_input_features(inputs: Dict[str, float]) -> Tuple[bool, List[str]]:
    """Validate user entered feature dictionary against realistic agronomic boundaries."""
    errors = []
    for feat, meta in FEATURE_METADATA.items():
        if feat not in inputs:
            errors.append(f"Missing parameter: {meta['name']} ({feat})")
            continue
        val = inputs[feat]
        if not isinstance(val, (int, float)):
            errors.append(f"Invalid type for {meta['name']}: must be a number.")
            continue
        if val < meta['min'] or val > meta['max']:
            errors.append(
                f"{meta['name']} value {val} {meta['unit']} is outside standard range "
                f"[{meta['min']}, {meta['max']}]."
            )
    return (len(errors) == 0), errors
