"""
Explainable AI (XAI) module using SHAP for FarmExplain.
Calculates individual feature contributions for predictions, creates visual waterfall/bar charts,
and generates accessible natural-language explanations in English and Kannada.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.train_model import load_model_artifacts
from src.preprocessing import FEATURE_NAMES, FEATURE_METADATA
from src.i18n import t, get_crop_display

# Color palette constants
COLOR_PRIMARY_GREEN = "#226943"
COLOR_LIGHT_GREEN = "#AED36F"
COLOR_WARNING_GOLD = "#E0AE4B"
COLOR_TEXT_MAIN = "#233027"
COLOR_BORDER = "#DAE6DB"
COLOR_BG_CARD = "#EFF7EF"


def explain_prediction(
    inputs: Dict[str, float],
    target_crop: Optional[str] = None,
    artifacts: Optional[Dict[str, Any]] = None,
    lang: str = "en"
) -> Dict[str, Any]:
    """
    Calculate SHAP feature contributions for a specific prediction instance.

    Returns:
        dict: {
            'target_crop': str,
            'base_value': float,
            'predicted_probability': float,
            'contributions': List[Dict[str, Any]],
            'positive_factors': List[Dict[str, Any]],
            'negative_factors': List[Dict[str, Any]],
            'text_explanation': str,
            'summary_points': List[str],
            'chart_figure': go.Figure,
        }
    """
    if artifacts is None:
        artifacts = load_model_artifacts()

    model = artifacts['model']
    classes = artifacts['classes']
    explainer = artifacts['explainer']

    input_df = pd.DataFrame([inputs])[FEATURE_NAMES]

    # Predict probability
    probs = model.predict_proba(input_df)[0]
    if target_crop is None or target_crop not in classes:
        best_idx = int(np.argmax(probs))
        target_crop = classes[best_idx]
    else:
        best_idx = classes.index(target_crop)

    predicted_prob = float(probs[best_idx])

    # Calculate SHAP values for this instance
    shap_raw = explainer.shap_values(input_df)

    # In shap 0.45+, shape is (n_samples, n_features, n_classes) or list of (n_samples, n_features)
    if isinstance(shap_raw, list):
        feat_shap = shap_raw[best_idx][0]
        base_val = float(explainer.expected_value[best_idx])
    else:
        # Array shape: (1, 7, 22)
        feat_shap = shap_raw[0, :, best_idx]
        if hasattr(explainer.expected_value, '__iter__'):
            base_val = float(explainer.expected_value[best_idx])
        else:
            base_val = float(explainer.expected_value)

    contributions = []
    for i, feat in enumerate(FEATURE_NAMES):
        shap_val = float(feat_shap[i])
        raw_val = float(inputs[feat])
        meta = FEATURE_METADATA[feat]
        unit = meta['unit']
        name = meta['name']

        direction = "positive" if shap_val > 0.001 else ("negative" if shap_val < -0.001 else "neutral")

        contributions.append({
            'feature': feat,
            'name': name,
            'value': raw_val,
            'unit': unit,
            'shap_value': shap_val,
            'abs_shap': abs(shap_val),
            'direction': direction,
            'influence_pct': round(shap_val * 100, 2)
        })

    # Sort contributions by absolute SHAP value
    contributions.sort(key=lambda x: x['abs_shap'], reverse=True)

    positive_factors = [c for c in contributions if c['direction'] == 'positive']
    negative_factors = [c for c in contributions if c['direction'] == 'negative']

    # Generate natural language explanation
    explanation_text, summary_points = _generate_natural_language_explanation(
        target_crop=target_crop,
        predicted_prob=predicted_prob,
        base_val=base_val,
        contributions=contributions,
        positive_factors=positive_factors,
        negative_factors=negative_factors,
        lang=lang
    )

    # Generate Plotly contribution chart
    chart_figure = _build_shap_bar_chart(
        contributions=contributions,
        target_crop=target_crop,
        base_val=base_val,
        predicted_prob=predicted_prob,
        lang=lang
    )

    return {
        'target_crop': target_crop,
        'base_value': base_val,
        'predicted_probability': predicted_prob,
        'contributions': contributions,
        'positive_factors': positive_factors,
        'negative_factors': negative_factors,
        'text_explanation': explanation_text,
        'summary_points': summary_points,
        'chart_figure': chart_figure,
    }


def _generate_natural_language_explanation(
    target_crop: str,
    predicted_prob: float,
    base_val: float,
    contributions: List[Dict[str, Any]],
    positive_factors: List[Dict[str, Any]],
    negative_factors: List[Dict[str, Any]],
    lang: str = "en"
) -> Tuple[str, List[str]]:
    """Synthesize plain-language agronomic explanation from SHAP values."""
    crop_display = get_crop_display(target_crop, lang)

    summary_points = []

    if lang == "kn":
        # Kannada explanation
        main_text = (
            f"ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ (AI) ಮಾದರಿಯು ನಿಮ್ಮ ಹೊಲದ ಪರಿಸ್ಥಿತಿಯನ್ನು ವಿಶ್ಲೇಷಿಸಿ "
            f"**{crop_display}** ಬೆಳೆಯನ್ನು ಪ್ರಮುಖವಾಗಿ ಶಿಫಾರಸು ಮಾಡಿದೆ (ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರ್: {predicted_prob*100:.1f}%).\n\n"
            f"ಈ ನಿರ್ಧಾರಕ್ಕೆ ಮುಖ್ಯ ಕಾರಣವೆಂದರೆ ನಿಮ್ಮ ಮಣ್ಣು ಮತ್ತು ಹವಾಮಾನದ ಮೌಲ್ಯಗಳು ಈ ಬೆಳೆಗೆ ಹೊಂದಾಣಿಕೆಯಾಗುವ ಮಾದರಿಗಳನ್ನು ಮಾದರಿಯು ಗುರುತಿಸಿದೆ."
        )

        for factor in positive_factors[:3]:
            feat_name_kn = t(f"feat_{factor['feature']}", 'kn')
            summary_points.append(
                f"✅ **{feat_name_kn}** ({factor['value']} {factor['unit']}): "
                f"ಈ ಬೆಳೆಯ ಆಯ್ಕೆಯನ್ನು ಬಲವಾಗಿ ಬೆಂಬಲಿಸಿದೆ (+{factor['influence_pct']}% ಪ್ರಭಾವ)."
            )

        for factor in negative_factors[:2]:
            feat_name_kn = t(f"feat_{factor['feature']}", 'kn')
            summary_points.append(
                f"⚠️ **{feat_name_kn}** ({factor['value']} {factor['unit']}): "
                f"ಈ ಮೌಲ್ಯವು ಪೂರ್ಣ ಹೊಂದಾಣಿಕೆಗೆ ಸ್ವಲ್ಪ ತಡೆ ಒಡ್ಡಿದೆ ({factor['influence_pct']}% ಪ್ರಭಾವ)."
            )

        if not negative_factors:
            summary_points.append("🌟 ನಿಮ್ಮ ಎಲ್ಲಾ ಮಣ್ಣು ಮತ್ತು ಹವಾಮಾನದ ಪರಿಸ್ಥಿತಿಗಳು ಈ ಬೆಳೆಗೆ ಅತ್ಯಂತ ಪೂರಕವಾಗಿವೆ.")

    else:
        # English explanation
        main_text = (
            f"The AI model selected **{crop_display}** as the most suitable crop with a model confidence score of "
            f"**{predicted_prob*100:.1f}%** because the field conditions closely match patterns learned from successful harvests in similar agro-climatic zones."
        )

        for factor in positive_factors[:3]:
            summary_points.append(
                f"✅ **{factor['name']}** ({factor['value']} {factor['unit']}): "
                f"Strongly supported recommending {target_crop.capitalize()} with a positive contribution of +{factor['influence_pct']} percentage points."
            )

        for factor in negative_factors[:2]:
            summary_points.append(
                f"⚠️ **{factor['name']}** ({factor['value']} {factor['unit']}): "
                f"Slightly lowered the model confidence score ({factor['influence_pct']} percentage points), indicating an area that could be optimized."
            )

        if not negative_factors:
            summary_points.append("🌟 All measured soil and climatic parameters are within optimal affinity zones for this crop.")

    return main_text, summary_points


def _build_shap_bar_chart(
    contributions: List[Dict[str, Any]],
    target_crop: str,
    base_val: float,
    predicted_prob: float,
    lang: str = "en"
) -> go.Figure:
    """Create clean diverging Plotly bar chart displaying exact SHAP feature contributions."""
    # Reverse so top influential feature appears at top of vertical axis
    display_items = list(reversed(contributions))

    feature_labels = [
        f"{item['name']} ({item['value']} {item['unit']})" for item in display_items
    ]
    shap_values = [item['shap_value'] for item in display_items]
    colors = [
        COLOR_PRIMARY_GREEN if v >= 0 else COLOR_WARNING_GOLD for v in shap_values
    ]
    text_labels = [
        f"{'+' if v >= 0 else ''}{v*100:.1f}%" for v in shap_values
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=feature_labels,
        x=shap_values,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color=COLOR_BORDER, width=1)
        ),
        text=text_labels,
        textposition='outside',
        textfont=dict(color=COLOR_TEXT_MAIN, size=12, family="sans-serif"),
        hoverinfo='text',
        hovertext=[
            f"<b>{item['name']}</b>: {item['value']} {item['unit']}<br>"
            f"SHAP Contribution: {item['shap_value']:+.4f} ({item['influence_pct']:+.1f}%)<br>"
            f"Direction: {'Supports' if item['shap_value'] >= 0 else 'Opposes'} {target_crop.capitalize()}"
            for item in display_items
        ]
    ))

    # Add vertical reference line at 0
    fig.add_vline(x=0, line_width=1.5, line_dash="solid", line_color="#889988")

    title_text = (
        f"SHAP Feature Influence for {target_crop.capitalize()}"
        if lang == 'en'
        else f"{target_crop.capitalize()} ಗಾಗಿ SHAP ಅಂಶಗಳ ಪ್ರಭಾವ"
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{title_text}</b>",
            font=dict(size=15, color=COLOR_TEXT_MAIN, family="sans-serif"),
            x=0.02
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F9FBF9",
        margin=dict(l=20, r=40, t=50, b=30),
        height=340,
        xaxis=dict(
            title=dict(
                text="Influence on Recommendation Score (SHAP)",
                font=dict(size=12, color=COLOR_TEXT_MAIN)
            ),
            showgrid=True,
            gridcolor=COLOR_BORDER,
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=12, color=COLOR_TEXT_MAIN)
        ),
        showlegend=False
    )

    return fig
