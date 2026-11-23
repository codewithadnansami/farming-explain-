"""
FarmExplain — Explainable AI-Powered Agricultural Decision Support System.
Main Streamlit Application Entry Point.
"""

from pathlib import Path
import streamlit as st

# Set page configuration must be first Streamlit call
st.set_page_config(
    page_title="FarmExplain — Explainable AI Agriculture DSS",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.train_model import load_model_artifacts
from src.i18n import t, TRANSLATIONS
from components.dashboard import render_dashboard
from components.recommendation import render_recommendation_engine
from components.explainability_view import render_explainability_view
from components.analytics_dashboard import render_analytics_dashboard
from components.what_if import render_what_if_simulator
from components.soil_scanner import render_soil_scanner
from components.about import render_about_page


@st.cache_resource(show_spinner="Loading trained agricultural model and SHAP explainer...")
def get_cached_artifacts():
    """Load model artifacts with Streamlit resource caching."""
    return load_model_artifacts()


def inject_custom_css():
    """Inject custom theme CSS styling."""
    css_path = Path("assets/styles/main.css")
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def main():
    # Inject CSS
    inject_custom_css()

    # Load Model Artifacts
    artifacts = get_cached_artifacts()

    # Initialize Session State
    if 'lang' not in st.session_state:
        st.session_state['lang'] = 'en'

    if 'current_page' not in st.session_state:
        st.session_state['current_page'] = 'Home Dashboard'

    if 'prediction_history' not in st.session_state:
        st.session_state['prediction_history'] = []

    # Sidebar Header & Navigation
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align: center; padding: 12px 0 16px 0;">
                <div style="font-size: 32px; margin-bottom: 4px;">🌱</div>
                <div style="font-size: 22px; font-weight: 800; color: #14412B; letter-spacing: -0.5px;">FarmExplain</div>
                <div style="font-size: 11.5px; font-weight: 600; color: #226943; text-transform: uppercase; letter-spacing: 1px;">
                    Explainable AI Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        # Language Selector
        lang_choice = st.radio(
            "🌐 " + t('language_select', st.session_state['lang']),
            options=['English', 'ಕನ್ನಡ (Kannada)'],
            index=0 if st.session_state['lang'] == 'en' else 1,
            horizontal=True
        )
        new_lang = 'en' if 'English' in lang_choice else 'kn'
        if new_lang != st.session_state['lang']:
            st.session_state['lang'] = new_lang
            st.rerun()

        cur_lang = st.session_state['lang']

        st.markdown("---")

        # Navigation Options
        nav_keys = [
            'Home Dashboard',
            'Crop Recommendation',
            'Explainable AI',
            'Data Analytics',
            'What-If Simulator',
            'Soil Report Scanner',
            'About the Model'
        ]

        # Localized navigation labels
        nav_labels = {
            'Home Dashboard': f"🏠 {t('nav_home', cur_lang)}",
            'Crop Recommendation': f"🌾 {t('nav_recommendation', cur_lang)}",
            'Explainable AI': f"🔍 {t('nav_xai', cur_lang)}",
            'Data Analytics': f"📈 {t('nav_analytics', cur_lang)}",
            'What-If Simulator': f"🧪 {t('nav_simulator', cur_lang)}",
            'Soil Report Scanner': f"📄 {t('nav_scanner', cur_lang)}",
            'About the Model': f"📖 {t('nav_about', cur_lang)}"
        }

        # Find current index
        try:
            curr_idx = nav_keys.index(st.session_state['current_page'])
        except ValueError:
            curr_idx = 0

        selected_page = st.radio(
            "🧭 Navigation Menu",
            options=nav_keys,
            index=curr_idx,
            format_func=lambda k: nav_labels[k],
            label_visibility="collapsed"
        )

        if selected_page != st.session_state['current_page']:
            st.session_state['current_page'] = selected_page
            st.rerun()

        st.markdown("---")

        # Sidebar Telemetry Badge
        st.markdown(
            f"""
            <div style="background-color: #EFF7EF; border: 1px solid #DAE6DB; border-radius: 8px; padding: 12px; font-size: 12px;">
                <div style="font-weight: 700; color: #226943; margin-bottom: 4px;">SYSTEM ACTIVE</div>
                <div><b>Model:</b> RandomForest (100 Trees)</div>
                <div><b>Test Accuracy:</b> {artifacts['metrics']['accuracy']*100:.2f}%</div>
                <div><b>Crops:</b> {len(artifacts['classes'])} Varieties</div>
                <div><b>XAI Engine:</b> TreeExplainer (SHAP)</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="text-align: center; font-size: 11.5px; color: #67776C;">
                <i>FarmExplain Decision Support System</i><br>
                <b>Understand. Decide. Grow.</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Page Routing
    cur_page = st.session_state['current_page']
    cur_lang = st.session_state['lang']

    if cur_page == 'Home Dashboard':
        render_dashboard(artifacts, lang=cur_lang)
    elif cur_page == 'Crop Recommendation':
        render_recommendation_engine(artifacts, lang=cur_lang)
    elif cur_page == 'Explainable AI':
        render_explainability_view(artifacts, lang=cur_lang)
    elif cur_page == 'Data Analytics':
        render_analytics_dashboard(artifacts, lang=cur_lang)
    elif cur_page == 'What-If Simulator':
        render_what_if_simulator(artifacts, lang=cur_lang)
    elif cur_page == 'Soil Report Scanner':
        render_soil_scanner(artifacts, lang=cur_lang)
    elif cur_page == 'About the Model':
        render_about_page(artifacts, lang=cur_lang)

    # Application Footer
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="border-top: 1px solid #DAE6DB; padding-top: 16px; margin-top: 32px; text-align: center; font-size: 12.5px; color: #67776C;">
            <b>FarmExplain — Explainable AI Agricultural Decision Support System</b><br>
            Developed with Scikit-learn, SHAP, and Streamlit &bull; <i>Understand. Decide. Grow.</i>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
