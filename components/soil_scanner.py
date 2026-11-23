"""
Soil Report Scanner Component for FarmExplain.
Allows uploading Soil Health Card images or PDFs, parses N, P, K, and pH using Tesseract OCR/PyPDF,
displays extracted values in editable fields, and mandates farmer confirmation before prediction.
"""

import streamlit as st
import pandas as pd
from PIL import Image
from pathlib import Path
import io

from src.soil_ocr import extract_soil_parameters_from_file
from src.prediction import predict_crop
from src.explainability import explain_prediction
from src.i18n import t

# Sample Soil Health Card Text templates for instant one-click demonstration
SAMPLE_REPORTS = {
    'Select a sample report to test...': None,
    'Sample 1: Karnataka Soil Health Card (Rice Paddy Zone)': (
        "GOVERNMENT OF KARNATAKA - DEPARTMENT OF AGRICULTURE\n"
        "SOIL HEALTH CARD (ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್)\n"
        "Farmer Name: Basavaraj Patil | Village: Mandya District\n"
        "Sample No: SHC-2024-8841\n"
        "---------------------------------------------------\n"
        "Parameters Tested:\n"
        "Available Nitrogen (N)   : 90.0 kg/ha  (High)\n"
        "Available Phosphorus (P) : 42.0 kg/ha  (Medium)\n"
        "Available Potassium (K)  : 43.0 kg/ha  (Medium)\n"
        "Soil Reaction (pH)       : 6.5         (Neutral)\n"
        "Electrical Conductivity  : 0.42 dS/m   (Normal)\n"
        "Organic Carbon (OC)      : 0.65 %\n"
        "Recommendation: Suitable for Paddy and Kharif cereals."
    ),
    'Sample 2: Vidarbha Cotton Soil Health Card (Black Soil)': (
        "CENTRAL SOIL TESTING LABORATORY\n"
        "SOIL HEALTH REPORT - MAHARASHTRA\n"
        "Survey No: 142/B, Wardha District\n"
        "---------------------------------------------------\n"
        "Nitrogen: 115.0 kg/ha\n"
        "Phosphorus: 48.0 kg/ha\n"
        "Potassium: 22.0 kg/ha\n"
        "Soil pH: 6.8\n"
        "Status: High Nitrogen black cotton soil."
    ),
    'Sample 3: Incomplete Laboratory Report (Missing Potassium)': (
        "REGIONAL AGRI TESTING CENTRE\n"
        "PRELIMINARY SOIL SLIP\n"
        "---------------------------------------------------\n"
        "Available N: 45.0 kg/ha\n"
        "Available P: 60.0 kg/ha\n"
        "pH: 7.2\n"
        "(Potassium test pending chemical reagent delivery)\n"
    )
}


def render_soil_scanner(artifacts: dict, lang: str = "en"):
    """Render the Soil Report Scanner OCR interface."""
    st.markdown(f"## 📄 {t('nav_scanner', lang)}")
    st.markdown(
        f"<p style='color: #67776C; font-size: 14.5px;'>Upload an official Soil Health Card (image or PDF) from a recognized soil testing laboratory. "
        f"FarmExplain will extract your laboratory N, P, K, and pH values via OCR. You can review, edit, and confirm before submitting for prediction.</p>",
        unsafe_allow_html=True
    )

    # Scientific Transparency Notice
    st.markdown(
        """
        <div class="farm-alert">
            ℹ️ <b>Scientific Note:</b> OCR parses printed or typed laboratory test certificates.
            A conventional camera photograph of raw dirt cannot determine chemical NPK or pH. Always use certified lab reports.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Demo Option: Quick Test Reports
    st.markdown("### 🧪 Quick Demonstration: Pre-Loaded Soil Health Cards")
    sample_choice = st.selectbox(
        "Try a sample Soil Testing Card:",
        options=list(SAMPLE_REPORTS.keys()),
        index=0
    )

    extracted_dict = {'N': None, 'P': None, 'K': None, 'ph': None}
    raw_preview = ""

    if SAMPLE_REPORTS[sample_choice]:
        raw_preview = SAMPLE_REPORTS[sample_choice]
        from src.soil_ocr import _parse_soil_values_from_text
        extracted_dict = _parse_soil_values_from_text(raw_preview)
        st.success(f"Loaded {sample_choice}. Extracted fields shown below.")

    st.markdown("---")
    st.markdown("### 📤 Upload Your Own Soil Health Card")
    uploaded_file = st.file_uploader(
        "Upload Soil Test Card (PNG, JPG, JPEG, or PDF):",
        type=['png', 'jpg', 'jpeg', 'pdf'],
        help="Upload clear scanned images or digital PDFs for best OCR accuracy."
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        with st.spinner("Extracting text and identifying soil parameters..."):
            res = extract_soil_parameters_from_file(file_bytes, uploaded_file.name)
            raw_preview = res['raw_text']
            extracted_dict = res['extracted_values']

            if res['success']:
                st.success("OCR completed successfully! Found soil parameters in document.")
            else:
                st.warning("OCR partial scan: Some parameters were not found in the text. Please fill them manually below.")

    # Show Extracted Text Preview
    if raw_preview:
        with st.expander("📄 View Extracted Text from Document", expanded=False):
            st.text_area("Raw Text Preview", raw_preview, height=140, disabled=True)

    # Farmer Confirmation & Editable Form
    st.markdown("### ✍️ Review & Confirm Extracted Soil Readings")
    st.markdown(
        "<div style='font-size: 13.5px; color: #233027; margin-bottom: 12px;'>"
        "Please inspect the values below. If any field was missed by OCR, type the correct lab reading before confirming."
        "</div>",
        unsafe_allow_html=True
    )

    with st.form("ocr_confirmation_form"):
        c1, c2 = st.columns(2)
        with c1:
            n_val = st.number_input(
                "Nitrogen (N) [kg/ha]",
                min_value=0.0, max_value=140.0,
                value=float(extracted_dict.get('N') or 50.0),
                step=1.0,
                help="Confirm Available Nitrogen"
            )
            p_val = st.number_input(
                "Phosphorus (P) [kg/ha]",
                min_value=5.0, max_value=145.0,
                value=float(extracted_dict.get('P') or 50.0),
                step=1.0,
                help="Confirm Available Phosphorus"
            )

        with c2:
            k_val = st.number_input(
                "Potassium (K) [kg/ha]",
                min_value=5.0, max_value=205.0,
                value=float(extracted_dict.get('K') or 50.0),
                step=1.0,
                help="Confirm Available Potassium"
            )
            ph_val = st.number_input(
                "Soil pH (3.5 - 9.9)",
                min_value=3.5, max_value=9.9,
                value=float(extracted_dict.get('ph') or 6.5),
                step=0.1,
                help="Confirm Soil pH Reaction"
            )

        st.markdown(
            """
            <div style="font-size: 12px; color: #67776C; margin: 8px 0;">
                Note: Soil Health Cards specify soil nutrients only. Weather conditions (temperature, humidity, rainfall) will use seasonal defaults or values set in the Recommender.
            </div>
            """,
            unsafe_allow_html=True
        )

        confirm_btn = st.form_submit_button(
            label="✅ Confirm & Apply Readings to Field Recommender",
            use_container_width=True
        )

    if confirm_btn:
        # Load into session state
        existing_weather = st.session_state.get('last_inputs', {})
        confirmed_inputs = {
            'N': float(n_val),
            'P': float(p_val),
            'K': float(k_val),
            'ph': float(ph_val),
            'temperature': float(existing_weather.get('temperature', 25.0)),
            'humidity': float(existing_weather.get('humidity', 70.0)),
            'rainfall': float(existing_weather.get('rainfall', 120.0)),
        }

        # Run model prediction
        pred_res = predict_crop(confirmed_inputs, artifacts=artifacts)
        exp_res = explain_prediction(confirmed_inputs, target_crop=pred_res['top_crop'], artifacts=artifacts, lang=lang)

        st.session_state['last_inputs'] = confirmed_inputs
        st.session_state['last_prediction'] = pred_res
        st.session_state['last_explanation'] = exp_res

        st.success(f"Values confirmed! AI predicted **{pred_res['top_crop'].capitalize()}** ({pred_res['confidence']*100:.1f}% confidence).")
        st.info("👉 Switch to the **Crop Recommendation** or **Explainable AI** tabs from the sidebar to inspect full rankings and SHAP graphs!")
