"""
About the Model Component for FarmExplain.
Transparent algorithmic governance, dataset provenance, architecture details,
evaluation methodology, limitations, and ethical decision-support disclaimers.
"""

import streamlit as st
from PIL import Image
from pathlib import Path
from src.i18n import t


def render_about_page(artifacts: dict, lang: str = "en"):
    """Render the Model Transparency and Governance page."""
    st.markdown(f"## 📖 {t('nav_about', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>Full technical documentation of FarmExplain's machine learning architecture, Explainable AI pipeline, training data, and agronomic operating boundaries.</p>",
        unsafe_allow_html=True
    )

    metrics = artifacts['metrics']

    # 1. Dataset Documentation
    st.markdown("### 1. Training Dataset & Provenance")
    st.markdown(
        f"""
        FarmExplain is trained on the benchmark <b>Agricultural Crop Recommendation Dataset</b>,
        comprising <b>{artifacts['metadata']['dataset_rows']} verified empirical records</b> spanning <b>{len(artifacts['classes'])} crop varieties</b>.
        <ul style="font-size: 14px; line-height: 1.6;">
            <li><b>Soil Chemistry Parameters:</b> Nitrogen (N ratio), Phosphorus (P ratio), Potassium (K ratio), and Soil pH.</li>
            <li><b>Climatic Parameters:</b> Ambient Air Temperature (°C), Relative Atmospheric Humidity (%), and Seasonal Precipitation / Rainfall (mm).</li>
            <li><b>Crop Varieties:</b> Rice, Maize, Chickpea, Kidney Beans, Pigeon Peas, Moth Beans, Mung Bean, Black Gram, Lentil, Pomegranate, Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Coconut, Cotton, Jute, and Coffee.</li>
            <li><b>Balance:</b> Exactly 100 uniformly distributed observations per crop category.</li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    # 2. Machine Learning Architecture (Random Forest)
    st.markdown("### 2. Machine Learning Architecture (Random Forest Classifier)")
    st.markdown(
        """
        The core prediction engine uses an ensemble of <b>100 de-correlated Decision Trees</b> (`RandomForestClassifier`).
        <ul style="font-size: 14px; line-height: 1.6;">
            <li><b>Bagging (Bootstrap Aggregation):</b> Each decision tree is trained on an independent bootstrap sample of the agricultural data.</li>
            <li><b>Random Subspace Feature Selection:</b> At each internal node split, a random subset of agronomic features is evaluated, preventing single dominant variables (like rainfall) from masking subtle soil nutrient interactions.</li>
            <li><b>Robustness to Outliers:</b> Tree ensembles handle non-linear biological thresholds (e.g. acidic vs alkaline soil boundaries) significantly better than linear or distance-based models.</li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    # 3. Explainable AI Methodology (SHAP)
    st.markdown("### 3. Explainable AI Methodology (SHAP TreeExplainer)")
    st.markdown(
        """
        FarmExplain integrates <b>SHAP (SHapley Additive exPlanations)</b>, an axiomatic framework rooted in cooperative game theory.
        <ul style="font-size: 14px; line-height: 1.6;">
            <li><b>Shapley Values:</b> Quantify the marginal contribution of each soil/weather feature toward the model's final class prediction probability.</li>
            <li><b>Additive Efficiency:</b> The base prior probability plus the sum of all individual feature SHAP values equals the exact posterior prediction score:
                <br><code>P(crop | x) = E[P(crop)] + ∑ φᵢ(x)</code>
            </li>
            <li><b>Local vs Global:</b> Provides granular individual explanations for each farm's specific field readings, as well as global importance profiles across the entire agro-climatic spectrum.</li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    # 4. Rigorous Evaluation
    st.markdown("### 4. Model Evaluation & Performance")
    st.markdown(
        f"""
        The model was evaluated using a strict <b>stratified 80/20 train/test split</b>:
        <ul style="font-size: 14px; line-height: 1.6;">
            <li><b>Training Set:</b> {metrics['train_sample_count']} samples (80%)</li>
            <li><b>Held-Out Test Set:</b> {metrics['test_sample_count']} samples (20%)</li>
            <li><b>Held-Out Test Accuracy:</b> <b>{metrics['accuracy']*100:.2f}%</b></li>
            <li><b>Macro F1-Score:</b> <b>{metrics['f1_macro']:.4f}</b></li>
            <li><b>Weighted F1-Score:</b> <b>{metrics['f1_weighted']:.4f}</b></li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    # 5. System Limitations & Non-Goals
    st.markdown("### 5. System Limitations & Boundaries")
    st.markdown(
        """
        To maintain scientific integrity, the limitations of this system must be recognized:
        <ul style="font-size: 14px; line-height: 1.6;">
            <li><b>No Market Price Forecasting:</b> FarmExplain evaluates bio-climatic suitability, not crop market price fluctuations or projected revenue.</li>
            <li><b>No Pest / Disease Outbreak Modeling:</b> Biological pest infestations, fungal pathogens, and virus vectors are outside the model's feature space.</li>
            <li><b>Static Microclimate Snapshot:</b> Input weather values represent seasonal or monthly averages, not extreme unseasonal weather shocks (e.g. sudden flash hailstorms).</li>
            <li><b>Soil Chemistry Scope:</b> Secondary micronutrients (Zinc, Boron, Iron, Manganese, Sulfur) are not represented in the base dataset.</li>
        </ul>
        """,
        unsafe_allow_html=True
    )

    # 6. Official Advisory Disclaimer
    st.markdown(
        """
        <div class="farm-alert-warning">
            ⚠️ <b>Decision Support System Disclaimer:</b><br>
            FarmExplain is an educational and consultative AI decision-support tool. It does <b>not</b> guarantee crop yield, farm revenue, or agronomic success.
            Farmers must always cross-examine recommendations with local Krishi Vigyan Kendras (KVK), district agriculture extension officers, and regional soil testing laboratories prior to sowing or capital investment.
        </div>
        """,
        unsafe_allow_html=True
    )
