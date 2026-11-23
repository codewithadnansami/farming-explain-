"""
Home Dashboard Component for FarmExplain.
Presents system overview, quick navigation triggers, model telemetry, and recent field prediction history.
"""

import streamlit as st
from PIL import Image
from pathlib import Path
from src.i18n import t, get_crop_display


def render_dashboard(artifacts: dict, lang: str = "en"):
    """Render the main agricultural home dashboard."""
    metrics = artifacts['metrics']
    classes = artifacts['classes']

    # Header Card with Brand Motto & Image
    hero_col1, hero_col2 = st.columns([3, 2])

    with hero_col1:
        st.markdown(
            f"""
            <div class="farm-hero-card">
                <div class="farm-badge">🌱 Hackathon Decision Support System</div>
                <div class="farm-title">
                    FarmExplain
                </div>
                <div class="farm-tagline">
                    <b>{t('app_tagline', lang)}</b>
                </div>
                <p style="color: #233027; font-size: 14.5px; line-height: 1.5; margin-bottom: 16px;">
                    FarmExplain combines high-accuracy agricultural machine learning with <b>Explainable AI (SHAP)</b>.
                    Unlike traditional recommendation systems that simply output a crop name, FarmExplain provides
                    transparent mathematical proof of <b>WHY</b> specific crops are recommended based on soil chemistry and weather patterns.
                </p>
                <div style="font-style: italic; color: #226943; font-weight: 600; font-size: 13.5px;">
                    "{t('brand_motto', lang)}"
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with hero_col2:
        img_path = Path("assets/images/hero_farm.jpg")
        if img_path.exists():
            image = Image.open(img_path)
            st.image(image, caption="Sustainable Farming & Decision Support", use_container_width=True)

    # Telemetry Cards: Model Status, Classes, Evaluation
    st.markdown("### 📊 System & AI Model Status")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{metrics['accuracy']*100:.2f}%</div>
                <div class="farm-metric-lbl">Held-Out Test Accuracy</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">{len(classes)}</div>
                <div class="farm-metric-lbl">Supported Crop Varieties</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">SHAP</div>
                <div class="farm-metric-lbl">TreeExplainer XAI Engine</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f"""
            <div class="farm-metric-box">
                <div class="farm-metric-val">RandomForest</div>
                <div class="farm-metric-lbl">Classification Algorithm</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Quick Action Navigators
    st.markdown("### 🚀 Quick Access Workflows")
    qa_col1, qa_col2, qa_col3 = st.columns(3)

    with qa_col1:
        st.markdown(
            """
            <div class="farm-card">
                <h4 style="color: #226943; margin-top: 0;">🌾 1. Crop Recommendation</h4>
                <p style="font-size: 13.5px; color: #67776C;">
                    Enter your soil Nitrogen, Phosphorus, Potassium, pH, and local weather to get ranked crop suitability predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.button("Start Crop Analysis", key="dash_goto_rec", use_container_width=True):
            st.session_state['current_page'] = "Crop Recommendation"
            st.rerun()

    with qa_col2:
        st.markdown(
            """
            <div class="farm-card">
                <h4 style="color: #226943; margin-top: 0;">🔍 2. Explainable AI</h4>
                <p style="font-size: 13.5px; color: #67776C;">
                    Inspect the SHAP feature contributions for your soil profile and understand positive vs limiting agronomic factors.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.button("Explore Explainable AI", key="dash_goto_xai", use_container_width=True):
            st.session_state['current_page'] = "Explainable AI"
            st.rerun()

    with qa_col3:
        st.markdown(
            """
            <div class="farm-card">
                <h4 style="color: #226943; margin-top: 0;">🧪 3. What-If Simulator</h4>
                <p style="font-size: 13.5px; color: #67776C;">
                    Test agricultural scenarios: adjust rainfall, fertilizer, or soil pH and see how AI recommendations change in real time.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.button("Launch What-If Simulator", key="dash_goto_whatif", use_container_width=True):
            st.session_state['current_page'] = "What-If Simulator"
            st.rerun()

    st.markdown("---")

    # Recent Prediction History & Active Field State
    hist_col1, hist_col2 = st.columns([1, 1])

    with hist_col1:
        st.markdown("### 📋 Active Field Condition Overview")
        if 'last_inputs' in st.session_state and st.session_state['last_inputs']:
            inp = st.session_state['last_inputs']
            st.markdown(
                f"""
                <div class="farm-card">
                    <div style="font-weight: 600; color: #226943; margin-bottom: 8px;">Soil Chemistry:</div>
                    <ul style="font-size: 13.5px; color: #233027; margin: 0 0 12px 16px;">
                        <li><b>Nitrogen (N):</b> {inp.get('N', 'N/A')} kg/ha</li>
                        <li><b>Phosphorus (P):</b> {inp.get('P', 'N/A')} kg/ha</li>
                        <li><b>Potassium (K):</b> {inp.get('K', 'N/A')} kg/ha</li>
                        <li><b>Soil pH:</b> {inp.get('ph', 'N/A')}</li>
                    </ul>
                    <div style="font-weight: 600; color: #226943; margin-bottom: 8px;">Microclimate & Weather:</div>
                    <ul style="font-size: 13.5px; color: #233027; margin: 0 0 0 16px;">
                        <li><b>Temperature:</b> {inp.get('temperature', 'N/A')} °C</li>
                        <li><b>Humidity:</b> {inp.get('humidity', 'N/A')} %</li>
                        <li><b>Rainfall:</b> {inp.get('rainfall', 'N/A')} mm</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("ℹ️ No active field measurements loaded yet. Enter your soil readings in the Crop Recommendation page or scan a Soil Health Card.")

    with hist_col2:
        st.markdown("### 🌾 Last Prediction Summary")
        if 'last_prediction' in st.session_state and st.session_state['last_prediction']:
            pred = st.session_state['last_prediction']
            crop_name = pred['top_crop']
            crop_disp = get_crop_display(crop_name, lang)
            conf = pred['confidence'] * 100

            st.markdown(
                f"""
                <div class="farm-card" style="border-left: 4px solid #226943;">
                    <div style="font-size: 13px; color: #67776C; font-weight: 600;">RECOMMENDED CROP</div>
                    <div style="font-size: 22px; font-weight: 700; color: #14412B; margin: 4px 0;">{crop_disp}</div>
                    <div style="margin: 8px 0;">
                        <span class="farm-badge">Confidence Score: {conf:.1f}%</span>
                    </div>
                    <p style="font-size: 13px; color: #233027; margin-top: 10px;">
                        Model successfully generated SHAP explainability insights for this harvest option.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("ℹ️ No recent predictions. Click **Start Crop Analysis** above to test your field conditions.")

    # Prediction History Table (Empty State or Session History)
    st.markdown("### 📜 Prediction History")
    history = st.session_state.get('prediction_history', [])
    if history:
        hist_records = []
        for item in history:
            crop_label = item['top_crop']
            hist_records.append({
                'Timestamp': item['timestamp'],
                'Recommended Crop': get_crop_display(crop_label, lang),
                'Confidence': f"{item['confidence']*100:.1f}%",
                'N': item['inputs']['N'],
                'P': item['inputs']['P'],
                'K': item['inputs']['K'],
                'pH': item['inputs']['ph'],
                'Temp (°C)': item['inputs']['temperature'],
                'Rainfall (mm)': item['inputs']['rainfall']
            })
        st.dataframe(hist_records, use_container_width=True)
    else:
        st.markdown(
            f"""
            <div class="farm-card-soft" style="text-align: center; color: #67776C;">
                <p style="margin: 0; font-size: 14px;">
                    {t('empty_history', lang)}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
