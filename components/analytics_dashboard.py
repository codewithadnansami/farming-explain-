"""
Data Analytics Dashboard Component for FarmExplain.
Presents genuine Plotly visual analytics:
- Training dataset distribution
- Model evaluation scorecards (Accuracy, Precision, Recall, F1)
- Interactive 22x22 confusion matrix heatmap
- Soil & climate feature distributions by crop
- Global Feature Importance (Gini vs SHAP)
"""

import streamlit as st
import pandas as pd
from src.data_loader import load_dataset
from src.analytics import (
    plot_crop_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_feature_distribution_by_crop
)
from src.i18n import t


def render_analytics_dashboard(artifacts: dict, lang: str = "en"):
    """Render the comprehensive analytics dashboard."""
    st.markdown(f"## 📈 {t('nav_analytics', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>Explore empirical analytics, cross-validated model evaluation metrics, and agronomic feature distributions across all 22 crop classes.</p>",
        unsafe_allow_html=True
    )

    metrics = artifacts['metrics']
    classes = artifacts['classes']

    # Section B: Model Evaluation Scorecards
    st.markdown("### 🎯 Held-Out Test Evaluation Scorecard")
    st.markdown(
        f"<div style='font-size: 13px; color: #67776C; margin-bottom: 12px;'>"
        f"Evaluated on {metrics['test_sample_count']} held-out test samples (20% stratified test split from {artifacts['metadata']['dataset_rows']} total records)."
        f"</div>",
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{metrics['accuracy']*100:.2f}%</div>
                <div class="farm-metric-lbl">Accuracy</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{metrics['precision_macro']*100:.2f}%</div>
                <div class="farm-metric-lbl">Macro Precision</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{metrics['recall_macro']*100:.2f}%</div>
                <div class="farm-metric-lbl">Macro Recall</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m4:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{metrics['f1_macro']:.4f}</div>
                <div class="farm-metric-lbl">Macro F1-Score</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Section E: Global Feature Importance
    st.markdown("### 🧠 Global Feature Importance: Model Gini vs Global SHAP")
    st.markdown(
        """
        <div style="font-size: 13.5px; color: #233027; margin-bottom: 10px;">
            <b>Distinction:</b> <i>Gini Importance</i> measures how often a feature is used to split nodes across the 100 Random Forest trees.
            <i>Global SHAP Importance</i> measures the average absolute impact each feature has on class probability across diverse crop test samples.
        </div>
        """,
        unsafe_allow_html=True
    )
    fig_feat = plot_feature_importance(
        metrics['gini_importance'],
        metrics['global_shap_importance']
    )
    st.plotly_chart(fig_feat, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Section C: Confusion Matrix Heatmap
    st.markdown("### 🔲 Interactive Confusion Matrix (Held-Out Test Set)")
    st.markdown(
        "<div style='font-size: 13.5px; color: #67776C; margin-bottom: 10px;'>Hover over matrix cells to inspect individual class prediction accuracy. The strong green diagonal verifies that each crop class achieves near-perfect classification.</div>",
        unsafe_allow_html=True
    )
    fig_cm = plot_confusion_matrix(metrics['confusion_matrix'], classes)
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Section A: Crop Class Distribution
    st.markdown("### 🌾 Crop Class Distribution in Dataset")
    df = load_dataset()
    fig_dist = plot_crop_distribution(df)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Section D: Soil & Weather Input Analysis
    st.markdown("### 🧪 Soil & Microclimate Distribution Explorer")
    st.markdown(
        "<div style='font-size: 13.5px; color: #67776C; margin-bottom: 10px;'>Select any parameter below to examine the agronomic range required by each crop in the scientific dataset.</div>",
        unsafe_allow_html=True
    )

    param_choice = st.selectbox(
        "Select Parameter to Visualize Across Crops:",
        options=['N', 'P', 'K', 'ph', 'temperature', 'humidity', 'rainfall'],
        format_func=lambda x: {
            'N': 'Nitrogen (N) [kg/ha]',
            'P': 'Phosphorus (P) [kg/ha]',
            'K': 'Potassium (K) [kg/ha]',
            'ph': 'Soil pH',
            'temperature': 'Temperature (°C)',
            'humidity': 'Humidity (%)',
            'rainfall': 'Rainfall (mm)'
        }.get(x, x)
    )

    fig_box = plot_feature_distribution_by_crop(df, feature=param_choice)
    st.plotly_chart(fig_box, use_container_width=True)
