"""
Explainable AI (SHAP) View Component for FarmExplain.
Presents detailed TreeExplainer feature contributions, diverging waterfall/bar charts,
comparative factor tables, and educational explanations of algorithmic decision boundaries.
"""

import streamlit as st
import pandas as pd
from PIL import Image
from pathlib import Path

from src.explainability import explain_prediction
from src.i18n import t, get_crop_display
from components.accessibility import render_voice_reader


def render_explainability_view(artifacts: dict, lang: str = "en"):
    """Render the Explainable AI (SHAP) analytical page."""
    st.markdown(f"## 🔍 {t('nav_xai', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>FarmExplain uses <b>SHAP (SHapley Additive exPlanations)</b> based on cooperative game theory. "
        f"This page explains exactly how each soil nutrient and weather factor pushed the model's confidence toward or away from each crop.</p>",
        unsafe_allow_html=True
    )

    # Check if there is an active prediction in session state
    last_inputs = st.session_state.get('last_inputs')
    last_pred = st.session_state.get('last_prediction')

    if not last_inputs or not last_pred:
        st.warning("⚠️ No field analysis data available yet. Please run an analysis in the **Crop Recommendation** section first, or load a preset below.")
        if st.button("Load Standard Sample Field & Analyze", key="xai_load_default"):
            sample_in = {
                'N': 90.0, 'P': 42.0, 'K': 43.0, 'temperature': 21.0, 'humidity': 82.0, 'ph': 6.5, 'rainfall': 205.0
            }
            from src.prediction import predict_crop
            pred_res = predict_crop(sample_in, artifacts=artifacts)
            exp_res = explain_prediction(sample_in, target_crop=pred_res['top_crop'], artifacts=artifacts, lang=lang)

            st.session_state['last_inputs'] = sample_in
            st.session_state['last_prediction'] = pred_res
            st.session_state['last_explanation'] = exp_res
            st.rerun()
        return

    classes = artifacts['classes']
    top_crop = last_pred['top_crop']

    # Crop selector for interactive SHAP inspection
    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        selected_crop = st.selectbox(
            "🌱 Select Crop to Inspect SHAP Decision Breakdown:",
            options=classes,
            index=classes.index(top_crop) if top_crop in classes else 0,
            format_func=lambda c: f"{get_crop_display(c, lang)} {'(AI Recommended)' if c == top_crop else ''}"
        )

    with col_sel2:
        st.markdown("<br>", unsafe_allow_html=True)
        is_top = (selected_crop == top_crop)
        badge_text = "Primary Recommendation" if is_top else "Alternative Candidate"
        badge_color = "#226943" if is_top else "#67776C"
        st.markdown(
            f"<div style='text-align: right; padding-top: 8px;'><span class='farm-badge' style='background-color: #EFF7EF; color: {badge_color};'>{badge_text}</span></div>",
            unsafe_allow_html=True
        )

    # Recalculate SHAP for the selected crop
    with st.spinner("Calculating Shapley values..."):
        explanation = explain_prediction(
            last_inputs,
            target_crop=selected_crop,
            artifacts=artifacts,
            lang=lang
        )

    # Display Top Summary Cards
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{explanation['base_value']*100:.2f}%</div>
                <div class="farm-metric-lbl">Base Rate (Prior Probability)</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{explanation['predicted_probability']*100:.1f}%</div>
                <div class="farm-metric-lbl">Model Confidence for {selected_crop.capitalize()}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        net_shap = sum(c['shap_value'] for c in explanation['contributions'])
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{'+' if net_shap>=0 else ''}{net_shap*100:.1f}%</div>
                <div class="farm-metric-lbl">Net Feature Contribution Sum</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Visual SHAP Bar Chart
    st.markdown("### 📊 SHAP Feature Contribution Divergence Chart")
    st.plotly_chart(explanation['chart_figure'], use_container_width=True)

    # Natural Language Summary & Voice Button
    st.markdown("### 🗣️ Plain-Language Agronomic Explanation")
    st.markdown(
        f"""
        <div class="farm-card-soft">
            <p style="font-size: 14.5px; line-height: 1.6; margin-bottom: 12px; color: #233027;">
                {explanation['text_explanation']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Bullet point breakdown
    for pt in explanation['summary_points']:
        st.markdown(f"- {pt}")

    # Read aloud button
    render_voice_reader(
        explanation['text_explanation'],
        button_label=f"🔊 Listen to SHAP Explanation ({selected_crop.capitalize()})",
        lang=lang
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Detailed Numerical Contribution Table
    st.markdown("### 📋 Individual Feature Contribution Breakdown")
    table_rows = []
    for c in explanation['contributions']:
        direction_label = "✅ Positive (+)" if c['direction'] == 'positive' else ("⚠️ Negative (-)" if c['direction'] == 'negative' else "Neutral")
        table_rows.append({
            'Feature Name': c['name'],
            'Measured Value': f"{c['value']} {c['unit']}",
            'SHAP Contribution': f"{c['shap_value']:+.4f}",
            'Influence (%)': f"{c['influence_pct']:+.2f}%",
            'Direction': direction_label
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # Agronomic Causation vs Model Behavior Note
    st.markdown(
        """
        <div class="farm-alert-warning">
            ⚠️ <b>Important Explainability Notice:</b> SHAP explains the <i>statistical behavior and decision path of the machine learning model</i>
            across its 100 decision trees. It reflects feature correlations in historical agricultural records, but does not substitute for laboratory agronomic soil pathology or local field microclimate assessments.
        </div>
        """,
        unsafe_allow_html=True
    )
