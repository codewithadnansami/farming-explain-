"""
What-If Simulator Component for FarmExplain.
Allows farmers to perturb soil and climate values, triggers real model inference,
recomputes SHAP attributions, and provides a clear comparative impact analysis.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.simulator import simulate_scenario
from src.preprocessing import FEATURE_METADATA, FEATURE_NAMES
from src.i18n import t, get_crop_display
from src.prediction import predict_crop
from src.explainability import explain_prediction


def render_what_if_simulator(artifacts: dict, lang: str = "en"):
    """Render the interactive What-If scenario simulator."""
    st.markdown(f"## 🧪 {t('nav_simulator', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>Test hypothetical agricultural interventions (e.g. applying nitrogen fertilizer, improving irrigation, soil liming to alter pH). "
        f"FarmExplain will rerun the trained machine learning model and recalculate SHAP values in real time to show how your recommendation shifts.</p>",
        unsafe_allow_html=True
    )

    # Initialize baseline inputs if not present
    if 'last_inputs' not in st.session_state or not st.session_state['last_inputs']:
        # Default baseline (e.g., Rice baseline)
        st.session_state['last_inputs'] = {
            'N': 90.0, 'P': 42.0, 'K': 43.0, 'temperature': 21.0, 'humidity': 82.0, 'ph': 6.5, 'rainfall': 202.0
        }
        st.session_state['last_prediction'] = predict_crop(st.session_state['last_inputs'], artifacts=artifacts)
        st.session_state['last_explanation'] = explain_prediction(
            st.session_state['last_inputs'],
            target_crop=st.session_state['last_prediction']['top_crop'],
            artifacts=artifacts,
            lang=lang
        )

    base_inputs = st.session_state['last_inputs']

    # Two columns: Baseline Field Parameters (Read-only) vs Simulated Field Parameters (Sliders)
    col_base, col_sim = st.columns([1, 1])

    with col_base:
        st.markdown(
            """
            <div style="background-color: #EFF7EF; border: 1px solid #DAE6DB; border-radius: 8px; padding: 12px; margin-bottom: 12px;">
                <div style="font-weight: 700; color: #14412B; font-size: 14px;">📍 Baseline Field Condition</div>
                <div style="font-size: 12.5px; color: #67776C;">Original values from your current analysis.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        base_df = pd.DataFrame([
            {
                'Parameter': FEATURE_METADATA[f]['name'],
                'Current Value': f"{base_inputs[f]} {FEATURE_METADATA[f]['unit']}"
            }
            for f in FEATURE_NAMES
        ])
        st.table(base_df)

    with col_sim:
        st.markdown(
            """
            <div style="background-color: #FFFFFF; border: 1px solid #DAE6DB; border-radius: 8px; padding: 12px; margin-bottom: 12px;">
                <div style="font-weight: 700; color: #226943; font-size: 14px;">🛠️ Simulated Interventions</div>
                <div style="font-size: 12.5px; color: #67776C;">Adjust sliders to simulate fertilizer or weather shifts.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        mod_n = st.slider("Nitrogen (N) [kg/ha]", 0.0, 140.0, float(base_inputs['N']), 1.0, key="sim_N")
        mod_p = st.slider("Phosphorus (P) [kg/ha]", 5.0, 145.0, float(base_inputs['P']), 1.0, key="sim_P")
        mod_k = st.slider("Potassium (K) [kg/ha]", 5.0, 205.0, float(base_inputs['K']), 1.0, key="sim_K")
        mod_ph = st.slider("Soil pH", 3.5, 9.9, float(base_inputs['ph']), 0.1, key="sim_ph")
        mod_temp = st.slider("Temperature (°C)", 8.0, 45.0, float(base_inputs['temperature']), 0.5, key="sim_temp")
        mod_humidity = st.slider("Humidity (%)", 14.0, 100.0, float(base_inputs['humidity']), 0.5, key="sim_humidity")
        mod_rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, float(base_inputs['rainfall']), 1.0, key="sim_rainfall")

    modified_inputs = {
        'N': float(mod_n),
        'P': float(mod_p),
        'K': float(mod_k),
        'ph': float(mod_ph),
        'temperature': float(mod_temp),
        'humidity': float(mod_humidity),
        'rainfall': float(mod_rainfall),
    }

    # Run Simulation
    sim_res = simulate_scenario(base_inputs, modified_inputs, artifacts=artifacts, lang=lang)

    st.markdown("---")
    st.markdown("### 📊 Scenario Comparison Results")

    # Side-by-side comparison cards
    res_col1, res_col2 = st.columns(2)

    base_crop = sim_res['base_prediction']['top_crop']
    mod_crop = sim_res['modified_prediction']['top_crop']
    base_conf = sim_res['base_prediction']['confidence'] * 100
    mod_conf = sim_res['modified_prediction']['confidence'] * 100

    with res_col1:
        st.markdown(
            f"""
            <div class="farm-card" style="border-top: 4px solid #67776C;">
                <div style="font-size: 12px; font-weight: 600; color: #67776C;">ORIGINAL OUTCOME</div>
                <h3 style="color: #14412B; margin: 6px 0;">{get_crop_display(base_crop, lang)}</h3>
                <div class="farm-badge">Confidence: {base_conf:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with res_col2:
        border_col = "#E0AE4B" if sim_res['crop_changed'] else "#226943"
        status_badge = "Crop Changed!" if sim_res['crop_changed'] else "Same Crop (Score Shifted)"
        st.markdown(
            f"""
            <div class="farm-card" style="border-top: 4px solid {border_col};">
                <div style="font-size: 12px; font-weight: 600; color: #226943;">SIMULATED OUTCOME ({status_badge})</div>
                <h3 style="color: #226943; margin: 6px 0;">{get_crop_display(mod_crop, lang)}</h3>
                <div class="farm-badge" style="background-color: #EFF7EF; color: #226943;">Confidence: {mod_conf:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Plain Language Narrative Summary
    st.markdown("#### 📝 Agronomic Impact Analysis")
    st.markdown(
        f"""
        <div class="farm-card-soft">
            <p style="font-size: 14.5px; line-height: 1.6; margin: 0; color: #233027;">
                {sim_res['narrative_summary']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # SHAP Shift Chart: How feature contributions changed between baseline and simulation
    st.markdown("#### 📈 SHAP Contribution Shifts")
    shap_shifts = sim_res['shap_deltas']
    features_labels = [s['name'] for s in shap_shifts]
    deltas = [s['delta_shap'] for s in shap_shifts]
    bar_colors = ["#226943" if d >= 0 else "#E0AE4B" for d in deltas]

    fig_delta = go.Figure()
    fig_delta.add_trace(go.Bar(
        x=features_labels,
        y=deltas,
        marker_color=bar_colors,
        text=[f"{'+' if d>=0 else ''}{d*100:.1f}%" for d in deltas],
        textposition='outside',
    ))
    fig_delta.add_hline(y=0, line_width=1, line_color="#889988")
    fig_delta.update_layout(
        title=dict(
            text=f"<b>Net Change in SHAP Influence for {mod_crop.capitalize()}</b>",
            font=dict(size=14, color="#233027")
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F9FBF9",
        xaxis=dict(showgrid=False),
        yaxis=dict(
            title="Change in SHAP Score",
            showgrid=True,
            gridcolor="#DAE6DB"
        ),
        height=320,
        margin=dict(l=20, r=20, t=50, b=30)
    )
    st.plotly_chart(fig_delta, use_container_width=True)

    # Input parameter changes table
    if sim_res['input_deltas']:
        st.markdown("#### 📋 Changed Parameters")
        delta_table = []
        for d in sim_res['input_deltas']:
            delta_table.append({
                'Parameter': d['name'],
                'Original': f"{d['base']} {d['unit']}",
                'Simulated': f"{d['modified']} {d['unit']}",
                'Difference': f"{'+' if d['diff']>0 else ''}{d['diff']:.1f} {d['unit']}",
                'Percent Shift': f"{'+' if d['pct_change']>0 else ''}{d['pct_change']:.1f}%"
            })
        st.dataframe(pd.DataFrame(delta_table), use_container_width=True)
