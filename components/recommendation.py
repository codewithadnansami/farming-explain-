"""
Crop Recommendation Component for FarmExplain.
Provides farmer-friendly field input forms, preset soil profiles, model prediction execution,
alternative ranking displays, and plain-language explanation summaries.
"""

from datetime import datetime
from PIL import Image
from pathlib import Path
import streamlit as st
import pandas as pd

from src.preprocessing import FEATURE_METADATA
from src.prediction import predict_crop
from src.explainability import explain_prediction
from src.i18n import t, get_crop_display
from components.accessibility import render_voice_reader, render_voice_input_widget

# Realistic soil sample presets for farmer convenience
FIELD_PRESETS = {
    'Custom (Manual Input)': None,
    'Alluvial Rice Basin (High Rain & N)': {
        'N': 90.0, 'P': 42.0, 'K': 43.0, 'temperature': 21.0, 'humidity': 82.0, 'ph': 6.5, 'rainfall': 205.0
    },
    'Black Soil Semi-Arid (Cotton/Pulses)': {
        'N': 118.0, 'P': 47.0, 'K': 20.0, 'temperature': 24.5, 'humidity': 80.0, 'ph': 6.8, 'rainfall': 75.0
    },
    'Red Loamy Soil (Maize & Millets)': {
        'N': 75.0, 'P': 45.0, 'K': 20.0, 'temperature': 25.0, 'humidity': 65.0, 'ph': 6.2, 'rainfall': 95.0
    },
    'Temperate Hill Soil (Apple/Horticulture)': {
        'N': 25.0, 'P': 130.0, 'K': 200.0, 'temperature': 22.0, 'humidity': 92.0, 'ph': 5.8, 'rainfall': 110.0
    },
    'Coastal Sandy Loam (Coconut/Plantation)': {
        'N': 22.0, 'P': 15.0, 'K': 30.0, 'temperature': 27.0, 'humidity': 95.0, 'ph': 6.0, 'rainfall': 175.0
    }
}


def render_recommendation_engine(artifacts: dict, lang: str = "en"):
    """Render the main Crop Recommendation Engine view."""
    st.markdown(f"## 🌾 {t('nav_recommendation', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>Enter your measured field conditions below to receive an AI-powered crop recommendation and immediate SHAP explainability insights.</p>",
        unsafe_allow_html=True
    )

    # Optional Voice Input Assistance widget
    with st.expander("🎙️ Voice Input & Guidance (Click to open)", expanded=False):
        render_voice_input_widget(lang=lang)

    # Preset Selector for quick demo or testing
    preset_choice = st.selectbox(
        "⚡ Quick Field Preset (Optional):",
        options=list(FIELD_PRESETS.keys()),
        index=0,
        help="Select a typical Indian agro-climatic profile to auto-fill the form, or enter your own readings."
    )

    active_preset = FIELD_PRESETS[preset_choice]

    # Pre-fill session state defaults or existing inputs
    current_inputs = st.session_state.get('last_inputs', {})
    if active_preset:
        default_vals = active_preset
    elif current_inputs:
        default_vals = current_inputs
    else:
        default_vals = {feat: meta['default'] for feat, meta in FEATURE_METADATA.items()}

    # Farmer Input Form
    with st.form("crop_recommendation_form"):
        col_soil, col_weather = st.columns(2)

        with col_soil:
            st.markdown(
                """
                <div style="background-color: #EFF7EF; border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; font-weight: 600; color: #14412B;">
                    🧪 Soil Chemistry (NPK & pH)
                </div>
                """,
                unsafe_allow_html=True
            )

            # Nitrogen
            val_n = st.number_input(
                f"{t('feat_N', lang)} (kg/ha)",
                min_value=float(FEATURE_METADATA['N']['min']),
                max_value=float(FEATURE_METADATA['N']['max']),
                value=float(default_vals.get('N', 50.0)),
                step=1.0,
                help=FEATURE_METADATA['N']['description']
            )

            # Phosphorus
            val_p = st.number_input(
                f"{t('feat_P', lang)} (kg/ha)",
                min_value=float(FEATURE_METADATA['P']['min']),
                max_value=float(FEATURE_METADATA['P']['max']),
                value=float(default_vals.get('P', 50.0)),
                step=1.0,
                help=FEATURE_METADATA['P']['description']
            )

            # Potassium
            val_k = st.number_input(
                f"{t('feat_K', lang)} (kg/ha)",
                min_value=float(FEATURE_METADATA['K']['min']),
                max_value=float(FEATURE_METADATA['K']['max']),
                value=float(default_vals.get('K', 50.0)),
                step=1.0,
                help=FEATURE_METADATA['K']['description']
            )

            # Soil pH
            val_ph = st.number_input(
                f"{t('feat_ph', lang)} (3.5 - 9.9)",
                min_value=float(FEATURE_METADATA['ph']['min']),
                max_value=float(FEATURE_METADATA['ph']['max']),
                value=float(default_vals.get('ph', 6.5)),
                step=0.1,
                help=FEATURE_METADATA['ph']['description']
            )

        with col_weather:
            st.markdown(
                """
                <div style="background-color: #EFF7EF; border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; font-weight: 600; color: #14412B;">
                    🌦️ Weather & Microclimate
                </div>
                """,
                unsafe_allow_html=True
            )

            # Temperature
            val_temp = st.number_input(
                f"{t('feat_temperature', lang)} (°C)",
                min_value=float(FEATURE_METADATA['temperature']['min']),
                max_value=float(FEATURE_METADATA['temperature']['max']),
                value=float(default_vals.get('temperature', 25.0)),
                step=0.5,
                help=FEATURE_METADATA['temperature']['description']
            )

            # Humidity
            val_humidity = st.number_input(
                f"{t('feat_humidity', lang)} (%)",
                min_value=float(FEATURE_METADATA['humidity']['min']),
                max_value=float(FEATURE_METADATA['humidity']['max']),
                value=float(default_vals.get('humidity', 70.0)),
                step=0.5,
                help=FEATURE_METADATA['humidity']['description']
            )

            # Rainfall
            val_rainfall = st.number_input(
                f"{t('feat_rainfall', lang)} (mm)",
                min_value=float(FEATURE_METADATA['rainfall']['min']),
                max_value=float(FEATURE_METADATA['rainfall']['max']),
                value=float(default_vals.get('rainfall', 120.0)),
                step=1.0,
                help=FEATURE_METADATA['rainfall']['description']
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button(
            label=f"🔍 {t('analyse_field_btn', lang)}",
            use_container_width=True
        )

    # Process Prediction
    if submit_btn:
        inputs_dict = {
            'N': float(val_n),
            'P': float(val_p),
            'K': float(val_k),
            'temperature': float(val_temp),
            'humidity': float(val_humidity),
            'ph': float(val_ph),
            'rainfall': float(val_rainfall),
        }

        with st.spinner("Analyzing soil chemistry, climatic parameters, and computing SHAP feature contributions..."):
            pred_result = predict_crop(inputs_dict, top_n=5, artifacts=artifacts)

            if not pred_result['success']:
                st.error("Validation Error: Please check entered values.")
                for err in pred_result['errors']:
                    st.warning(err)
                return

            # Compute SHAP explanation for the recommended crop
            exp_result = explain_prediction(
                inputs_dict,
                target_crop=pred_result['top_crop'],
                artifacts=artifacts,
                lang=lang
            )

            # Store in session state
            st.session_state['last_inputs'] = inputs_dict
            st.session_state['last_prediction'] = pred_result
            st.session_state['last_explanation'] = exp_result

            # Add to prediction history
            if 'prediction_history' not in st.session_state:
                st.session_state['prediction_history'] = []

            st.session_state['prediction_history'].insert(0, {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'top_crop': pred_result['top_crop'],
                'confidence': pred_result['confidence'],
                'inputs': inputs_dict
            })

    # Render Current Prediction Results
    if 'last_prediction' in st.session_state and st.session_state['last_prediction']:
        _render_prediction_results(
            st.session_state['last_prediction'],
            st.session_state.get('last_explanation'),
            st.session_state['last_inputs'],
            lang=lang
        )


def _render_prediction_results(
    pred: dict,
    exp: dict,
    inputs: dict,
    lang: str = "en"
):
    """Render the visual prediction scorecard, rankings, and explanations."""
    top_crop = pred['top_crop']
    crop_display = get_crop_display(top_crop, lang)
    conf = pred['confidence']

    st.markdown("---")
    st.markdown("### 🏆 Field Analysis Results")

    # Hero Result Banner
    banner_col, img_col = st.columns([3, 1])
    with banner_col:
        st.markdown(
            f"""
            <div class="recommendation-banner">
                <div style="font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: #AED36F; font-weight: 600;">
                    {t('recommended_crop', lang)}
                </div>
                <h2>{crop_display}</h2>
                <div style="margin: 12px 0;">
                    <span class="score-pill">Model Confidence Score: {conf*100:.1f}%</span>
                </div>
                <p>
                    {exp['text_explanation'] if exp else 'AI model generated real prediction based on Random Forest classifier.'}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with img_col:
        # Display supporting agriculture photo
        photo_path = Path("assets/images/soil_seedling.jpg")
        if photo_path.exists():
            st.image(Image.open(photo_path), caption="Recommended Harvest", use_container_width=True)

    # Read Aloud Voice Button for Accessibility
    if exp:
        spoken_summary = (
            f"The AI recommends {top_crop} with a confidence score of {int(conf*100)} percent. "
            f"Key supporting factors include {exp['positive_factors'][0]['name']} at {exp['positive_factors'][0]['value']} {exp['positive_factors'][0]['unit']}."
            if exp.get('positive_factors') else f"The AI recommends {top_crop}."
        )
        render_voice_reader(spoken_summary, button_label=f"🔊 {t('read_aloud_btn', lang)}", lang=lang)

    # Why the model selected this crop (Key Factors)
    st.markdown(f"#### 💡 {t('why_selected', lang)}")
    if exp:
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown(
                """
                <div style="font-weight: 600; color: #226943; font-size: 14px; margin-bottom: 6px;">
                    ✅ Supporting Field Conditions (Positive SHAP Pull)
                </div>
                """,
                unsafe_allow_html=True
            )
            for factor in exp['positive_factors'][:3]:
                st.markdown(
                    f"""
                    <div class="factor-pill-pos">
                        <b>{factor['name']} = {factor['value']} {factor['unit']}</b><br>
                        Contributed <b>+{factor['influence_pct']}%</b> toward selecting {top_crop.capitalize()}.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with f_col2:
            st.markdown(
                """
                <div style="font-weight: 600; color: #8C6212; font-size: 14px; margin-bottom: 6px;">
                    ⚠️ Limiting Field Conditions (Negative SHAP Drag)
                </div>
                """,
                unsafe_allow_html=True
            )
            if exp['negative_factors']:
                for factor in exp['negative_factors'][:2]:
                    st.markdown(
                        f"""
                        <div class="factor-pill-neg">
                            <b>{factor['name']} = {factor['value']} {factor['unit']}</b><br>
                            Restricted model confidence by <b>{factor['influence_pct']}%</b>.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    """
                    <div class="factor-pill-pos">
                        🌟 <b>Zero limiting constraints:</b> All soil and weather factors align harmoniously with this crop's ideal requirements.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # Alternative Crop Rankings
    st.markdown(f"#### 📊 {t('alternative_crops', lang)}")
    rank_cols = st.columns(len(pred['rankings'][:4]))
    for i, r in enumerate(pred['rankings'][:4]):
        with rank_cols[i]:
            c_disp = get_crop_display(r['crop'], lang)
            sc = r['score'] * 100
            st.markdown(
                f"""
                <div class="farm-card" style="text-align: center;">
                    <div style="font-size: 12px; color: #67776C; font-weight: 600;">Rank #{i+1}</div>
                    <div style="font-size: 16px; font-weight: 700; color: #226943; margin: 4px 0;">{c_disp}</div>
                    <div class="farm-badge">{sc:.1f}% Score</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Transparency Advisory
    st.markdown(
        f"""
        <div class="farm-alert">
            ℹ️ <b>Agronomic Advisory:</b> {t('disclaimer_short', lang)}
            Model class probabilities represent algorithmic pattern affinity on training data, not guaranteed field yield.
        </div>
        """,
        unsafe_allow_html=True
    )
