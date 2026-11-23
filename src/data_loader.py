"""
Data loader module for FarmExplain.
Loads, validates, and provides metadata for the agricultural crop recommendation dataset.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']

FEATURE_RANGES = {
    'N': (0, 140, 'kg/ha', 'Nitrogen ratio in soil'),
    'P': (5, 145, 'kg/ha', 'Phosphorus ratio in soil'),
    'K': (5, 205, 'kg/ha', 'Potassium ratio in soil'),
    'temperature': (8.0, 45.0, '°C', 'Ambient temperature'),
    'humidity': (14.0, 100.0, '%', 'Relative humidity'),
    'ph': (3.5, 9.9, 'pH', 'Soil pH (acidity/alkalinity)'),
    'rainfall': (20.0, 300.0, 'mm', 'Total rainfall / precipitation'),
}


def load_dataset(data_path: str = "data/crop_recommendation.csv") -> pd.DataFrame:
    """Load and validate the crop recommendation dataset."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    df = pd.read_csv(path)

    # Validate column presence
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    # Check for nulls
    if df.isnull().any().any():
        df = df.dropna().reset_index(drop=True)

    # Ensure correct data types
    for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['label'] = df['label'].astype(str).str.strip().str.lower()
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate summary statistics for display in UI and analytics."""
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    summary = {
        'total_records': int(len(df)),
        'num_crops': int(df['label'].nunique()),
        'crops': sorted(df['label'].unique().tolist()),
        'class_distribution': df['label'].value_counts().to_dict(),
        'feature_stats': df[features].describe().to_dict(),
        'feature_ranges': {
            feat: {
                'min': float(df[feat].min()),
                'max': float(df[feat].max()),
                'mean': float(df[feat].mean()),
                'std': float(df[feat].std()),
                'unit': FEATURE_RANGES[feat][2],
                'desc': FEATURE_RANGES[feat][3],
            }
            for feat in features
        }
    }
    return summary
