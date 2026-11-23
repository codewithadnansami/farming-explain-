"""
Internationalization (i18n) module for FarmExplain.
Provides English and Kannada (ಕನ್ನಡ) localized strings, crop translations, and guidance messages.
"""

from typing import Dict, Any

CROP_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    'rice': {'en': 'Rice', 'kn': 'ಭತ್ತ', 'icon': '🌾'},
    'maize': {'en': 'Maize', 'kn': 'ಮೆಕ್ಕೆಜೋಳ', 'icon': '🌽'},
    'chickpea': {'en': 'Chickpea', 'kn': 'ಕಡಲೆ ಕಾಳು', 'icon': '🌱'},
    'kidneybeans': {'en': 'Kidney Beans', 'kn': 'ರಾಜಮಾ', 'icon': '🫘'},
    'pigeonpeas': {'en': 'Pigeon Peas (Tur)', 'kn': 'ತೊಗರಿ ಬೇಳೆ', 'icon': '🌿'},
    'mothbeans': {'en': 'Moth Beans', 'kn': 'ಮಡಿಕೆ ಕಾಳು', 'icon': '🌱'},
    'mungbean': {'en': 'Mung Bean', 'kn': 'ಹೆಸರು ಕಾಳು', 'icon': '🌿'},
    'blackgram': {'en': 'Black Gram (Urad)', 'kn': 'ಉದ್ದಿನ ಕಾಳು', 'icon': '🌱'},
    'lentil': {'en': 'Lentil (Masoor)', 'kn': 'ಮಸೂರ ಬೇಳೆ', 'icon': '🍲'},
    'pomegranate': {'en': 'Pomegranate', 'kn': 'ದಾಳಿಂಬೆ', 'icon': '🍎'},
    'banana': {'en': 'Banana', 'kn': 'ಬಾಳೆಹಣ್ಣು', 'icon': '🍌'},
    'mango': {'en': 'Mango', 'kn': 'ಮಾವಿನಹಣ್ಣು', 'icon': '🥭'},
    'grapes': {'en': 'Grapes', 'kn': 'ದ್ರಾಕ್ಷಿ', 'icon': '🍇'},
    'watermelon': {'en': 'Watermelon', 'kn': 'ಕಲ್ಲಂಗಡಿ', 'icon': '🍉'},
    'muskmelon': {'en': 'Muskmelon', 'kn': 'ಕರಬೂಜ', 'icon': '🍈'},
    'apple': {'en': 'Apple', 'kn': 'ಸೇಬು', 'icon': '🍏'},
    'orange': {'en': 'Orange', 'kn': 'ಕಿತ್ತಳೆ', 'icon': '🍊'},
    'papaya': {'en': 'Papaya', 'kn': 'ಪಪ್ಪಾಯಿ', 'icon': '🍈'},
    'coconut': {'en': 'Coconut', 'kn': 'ತೆಂಗಿನಕಾಯಿ', 'icon': '🥥'},
    'cotton': {'en': 'Cotton', 'kn': 'ಹತ್ತಿ', 'icon': '☁️'},
    'jute': {'en': 'Jute', 'kn': 'ಸೆಣಬು', 'icon': '🌾'},
    'coffee': {'en': 'Coffee', 'kn': 'ಕಾಫಿ', 'icon': '☕'},
}

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # App Title & Branding
    'app_title': {
        'en': 'FarmExplain',
        'kn': 'ಫಾರ್ಮ್‌ಎಕ್ಸ್‌ಪ್ಲೇನ್ (FarmExplain)'
    },
    'app_tagline': {
        'en': 'Explainable AI-Powered Agricultural Decision Support System',
        'kn': 'ವಿವರಣಾತ್ಮಕ ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ (XAI) ಆಧಾರಿತ ಕೃಷಿ ನಿರ್ಧಾರ ಬೆಂಬಲ ವ್ಯವಸ್ಥೆ'
    },
    'brand_motto': {
        'en': 'Understand. Decide. Grow.',
        'kn': 'ಅರ್ಥಮಾಡಿಕೊಳ್ಳಿ. ನಿರ್ಧರಿಸಿ. ಬೆಳೆಯಿರಿ.'
    },

    # Navigation Items
    'nav_home': {'en': 'Home Dashboard', 'kn': 'ಮುಖಪುಟ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್'},
    'nav_recommendation': {'en': 'Crop Recommendation', 'kn': 'ಬೆಳೆ ಶಿಫಾರಸು'},
    'nav_xai': {'en': 'Explainable AI (SHAP)', 'kn': 'ವಿವರಣಾತ್ಮಕ AI (SHAP)'},
    'nav_analytics': {'en': 'Data Analytics', 'kn': 'ದತ್ತಾಂಶ ವಿಶ್ಲೇಷಣೆ'},
    'nav_simulator': {'en': 'What-If Simulator', 'kn': 'ಪರ್ಯಾಯ ಸನ್ನಿವೇಶ ಪರೀಕ್ಷಕ'},
    'nav_scanner': {'en': 'Soil Report Scanner', 'kn': 'ಮಣ್ಣಿನ ವರದಿ ಸ್ಕ್ಯಾನರ್'},
    'nav_about': {'en': 'About the Model', 'kn': 'ಮಾದರಿಯ ವಿವರಣೆ'},

    # Common UI
    'language_select': {'en': 'Select Language', 'kn': 'ಭಾಷೆ ಆಯ್ಕೆಮಾಡಿ'},
    'analyse_field_btn': {'en': 'ANALYSE MY FIELD', 'kn': 'ನನ್ನ ಹೊಲವನ್ನು ವಿಶ್ಲೇಷಿಸಿ'},
    'voice_input_btn': {'en': 'Voice Input (Microphone)', 'kn': 'ಧ್ವನಿ ಇನ್ಪುಟ್ (ಮೈಕ್ರೊಫೋನ್)'},
    'read_aloud_btn': {'en': 'Read Recommendation Aloud', 'kn': 'ಶಿಫಾರಸನ್ನು ಗಟ್ಟಿಯಾಗಿ ಓದಿ'},
    'recommended_crop': {'en': 'Top Recommended Crop', 'kn': 'ಮುಖ್ಯ ಶಿಫಾರಸು ಮಾಡಲಾದ ಬೆಳೆ'},
    'model_confidence': {'en': 'Model Class Score', 'kn': 'ಮಾದರಿಯ ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರ್'},
    'alternative_crops': {'en': 'Alternative Crop Options', 'kn': 'ಪರ್ಯಾಯ ಬೆಳೆ ಆಯ್ಕೆಗಳು'},
    'why_selected': {'en': 'Why did the AI choose this crop?', 'kn': 'AI ಈ ಬೆಳೆಯನ್ನು ಏಕೆ ಆಯ್ಕೆ ಮಾಡಿದೆ?'},
    'empty_history': {'en': 'No prediction history yet. Run your first field analysis above!', 'kn': 'ಇನ್ನೂ ಯಾವುದೇ ಇತಿಹಾಸವಿಲ್ಲ. ನಿಮ್ಮ ಮೊದಲ ಹೊಲದ ವಿಶ್ಲೇಷಣೆ ನಡೆಸಿ!'},
    'disclaimer_short': {
        'en': 'FarmExplain is an advisory decision support system. Verify recommendations with local agronomy officers before purchasing seeds.',
        'kn': 'ಫಾರ್ಮ್‌ಎಕ್ಸ್‌ಪ್ಲೇನ್ ಒಂದು ಸಲಹಾ ವ್ಯವಸ್ಥೆಯಾಗಿದೆ. ಬೀಜ ಖರೀದಿಸುವ ಮುನ್ನ ಸ್ಥಳೀಯ ಕೃಷಿ ತಜ್ಞರೊಂದಿಗೆ ದೃಢಪಡಿಸಿಕೊಳ್ಳಿ.'
    },

    # Features
    'feat_N': {'en': 'Nitrogen (N)', 'kn': 'ಸಾರಜನಕ (N)'},
    'feat_P': {'en': 'Phosphorus (P)', 'kn': 'ರಂಜಕ (P)'},
    'feat_K': {'en': 'Potassium (K)', 'kn': 'ಪೊಟ್ಯಾಷ್ (K)'},
    'feat_temperature': {'en': 'Temperature', 'kn': 'ಉಷ್ಣಾಂಶ'},
    'feat_humidity': {'en': 'Humidity', 'kn': 'ಆರ್ದ್ರತೆ'},
    'feat_ph': {'en': 'Soil pH', 'kn': 'ಮಣ್ಣಿನ pH'},
    'feat_rainfall': {'en': 'Rainfall', 'kn': 'ಮಳೆ ಪ್ರಮಾಣ'},
}


def t(key: str, lang: str = 'en') -> str:
    """Return localized string for the specified key and language."""
    if key in TRANSLATIONS:
        return TRANSLATIONS[key].get(lang, TRANSLATIONS[key].get('en', key))
    return key


def get_crop_display(crop_name: str, lang: str = 'en') -> str:
    """Return formatted crop name with icon and local name."""
    c = crop_name.lower().strip()
    if c in CROP_TRANSLATIONS:
        info = CROP_TRANSLATIONS[c]
        icon = info.get('icon', '🌱')
        if lang == 'kn':
            return f"{icon} {info['kn']} ({info['en']})"
        return f"{icon} {info['en']}"
    return f"🌱 {crop_name.capitalize()}"
