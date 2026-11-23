# FarmExplain — Explainable AI-Powered Agricultural Decision Support System

> **"Understand. Decide. Grow."**

FarmExplain is an agricultural decision-support web application engineered for farmers, agronomists, and agricultural policymakers. While traditional crop recommendation systems act as "black boxes" that merely output a crop name, FarmExplain provides transparent, mathematical, and farmer-accessible explanations of **WHY** specific crops are recommended based on cooperative game theory (**SHAP**).

---

## 🌾 Key Features

1. **High-Accuracy Crop Recommendation Engine**
   - Trained on empirical agricultural records with 22 crop classes.
   - Evaluates soil chemistry (Nitrogen, Phosphorus, Potassium, pH) and microclimate (Temperature, Humidity, Rainfall).
   - Delivers posterior class confidence scores and ranked alternatives with zero hardcoded values.

2. **Explainable AI (SHAP Integration)**
   - Integrates `shap.TreeExplainer` with a 100-tree Random Forest Classifier.
   - Computes exact marginal feature contributions (positive pull vs. limiting constraints).
   - Generates diverging feature attribution charts and natural-language agronomic explanations.

3. **Interactive What-If Scenario Simulator**
   - Enables farmers to test agricultural interventions (e.g., adding nitrogen fertilizer, increasing irrigation, adjusting soil pH).
   - Re-runs real-time model inference and recalculates SHAP attributions dynamically.
   - Compares baseline vs. simulated recommendations with net contribution shift analysis.

4. **Visual Data Analytics Dashboard**
   - Interactive 22×22 Confusion Matrix heatmap on held-out test data (**99.55% test accuracy**).
   - Comparative Global Feature Importance (Random Forest Gini Impurity vs. Mean Absolute SHAP).
   - Dynamic soil and microclimate parameter distributions across all 22 crop varieties.

5. **Soil Report Scanner (OCR & PDF)**
   - Parses official Soil Health Cards using Tesseract OCR and PyPDF.
   - Extracts Available Nitrogen (N), Phosphorus (P), Potassium (K), and pH.
   - Requires farmer confirmation and manual edits before model inference.

6. **Farmer Accessibility**
   - Full bilingual support in **English** and **Kannada (ಕನ್ನಡ)**.
   - In-browser Text-to-Speech (Speech Synthesis API) for reading recommendations and explanations aloud.
   - In-browser Voice Input (Speech Recognition API) for hands-free field data entry.

7. **Transparent Model Governance**
   - Comprehensive documentation of model limitations, evaluation methodology, and dataset boundaries.
   - Clear ethical disclaimers separating statistical DSS guidance from real-world agronomic liability.

---

## 🎨 Design System

FarmExplain uses a modern green-and-white agricultural technology theme:

| Element | Hex Code | Purpose |
|---|---|---|
| Primary Green | `#226943` | Main buttons, brand headers, positive SHAP pull |
| Deep Forest Green | `#14412B` | Headings, active states, high contrast text |
| Light Green | `#AED36F` | Accents, score pills, secondary charts |
| Soft Background | `#EFF7EF` | Card backgrounds, badge containers |
| Main Background | `#FFFFFF` | Page canvas, card surfaces |
| Main Text | `#233027` | Primary body typography |
| Secondary Text | `#67776C` | Captions, metadata, helper text |
| Borders | `#DAE6DB` | Dividers, card strokes, table borders |
| Warning Accent | `#E0AE4B` | Limiting factors, alerts, neutral shifts |

---

## 📂 Project Structure

```
FarmExplain/
│
├── app.py                      # Main Streamlit application entry point
├── requirements.txt            # Python dependencies
├── README.md                   # System documentation
│
├── data/
│   └── crop_recommendation.csv # 2,200-sample balanced agricultural dataset
│
├── models/
│   └── crop_model.joblib       # Persisted Random Forest model, metrics & SHAP explainer
│
├── src/
│   ├── data_loader.py          # Dataset loading and validation
│   ├── preprocessing.py        # Feature metadata and train/test splitting
│   ├── train_model.py          # Model training, evaluation, and artifact serialization
│   ├── prediction.py           # Multi-class inference and ranking
│   ├── explainability.py       # SHAP TreeExplainer calculation and natural-language synthesis
│   ├── analytics.py            # Plotly analytics and confusion matrix generation
│   ├── simulator.py            # What-If scenario perturbation and delta analysis
│   ├── soil_ocr.py             # OCR parsing for Soil Health Cards
│   └── i18n.py                 # English and Kannada localization dictionary
│
├── components/
│   ├── dashboard.py            # Home dashboard with telemetry and history
│   ├── recommendation.py       # Field input form and prediction results
│   ├── explainability_view.py  # Granular SHAP inspection view
│   ├── analytics_dashboard.py  # Model evaluation and dataset analytics
│   ├── what_if.py              # Scenario simulator interface
│   ├── soil_scanner.py         # Soil test certificate OCR scanner
│   ├── about.py                # Model transparency and governance
│   └── accessibility.py        # Web Speech Synthesis & Recognition components
│
└── assets/
    ├── images/                 # Genuine agricultural photography
    └── styles/
        └── main.css            # Strict agricultural design system stylesheet
```

---

## 🚀 Installation and Quick Start

### 1. Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- Tesseract OCR (`brew install tesseract` on macOS or `sudo apt-get install tesseract-ocr` on Linux)

### 2. Setup Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Retrain Model (Optional)
The pre-trained model artifact is included in `models/crop_model.joblib`. To retrain from scratch:
```bash
python -m src.train_model
```

### 4. Launch Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Model Performance Summary

- **Dataset Size:** 2,200 balanced records (100 per crop class)
- **Crops (22 Classes):** Rice, Maize, Chickpea, Kidneybeans, Pigeonpeas, Mothbeans, Mungbean, Blackgram, Lentil, Pomegranate, Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Coconut, Cotton, Jute, Coffee
- **Algorithm:** `RandomForestClassifier` (100 Estimators, max_depth=16)
- **Held-Out Test Accuracy:** **99.55%**
- **Macro F1-Score:** **0.9955**
- **Weighted F1-Score:** **0.9955**
- **Explainability Engine:** `shap.TreeExplainer` (Exact multi-class tree Shapley values)

---

## 📜 Ethical Advisory
FarmExplain is an educational and advisory decision-support system. It does not replace on-site agronomic inspection by certified agricultural extension officers or Krishi Vigyan Kendras (KVK).
