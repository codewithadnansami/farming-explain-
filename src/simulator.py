"""
What-If Simulator module for FarmExplain.
Allows farmers to modify soil and climate inputs, triggers real model inference,
computes comparative SHAP explanations, and highlights the exact factors causing prediction changes.
"""

from typing import Dict, Any, List, Tuple
from src.prediction import predict_crop
from src.explainability import explain_prediction
from src.preprocessing import FEATURE_NAMES, FEATURE_METADATA
from src.i18n import get_crop_display, t


def simulate_scenario(
    base_inputs: Dict[str, float],
    modified_inputs: Dict[str, float],
    artifacts: Dict[str, Any] = None,
    lang: str = "en"
) -> Dict[str, Any]:
    """
    Run genuine before-and-after simulation.

    Returns:
        dict: {
            'base_prediction': dict,
            'modified_prediction': dict,
            'base_explanation': dict,
            'modified_explanation': dict,
            'crop_changed': bool,
            'input_deltas': List[dict],
            'shap_deltas': List[dict],
            'narrative_summary': str
        }
    """
    # 1. Real inference on baseline
    base_pred = predict_crop(base_inputs, top_n=3, artifacts=artifacts)
    if not base_pred['success']:
        return {'success': False, 'errors': base_pred['errors']}

    # 2. Real inference on modified
    mod_pred = predict_crop(modified_inputs, top_n=3, artifacts=artifacts)
    if not mod_pred['success']:
        return {'success': False, 'errors': mod_pred['errors']}

    # 3. Real SHAP calculation for baseline top crop
    base_top_crop = base_pred['top_crop']
    base_exp = explain_prediction(base_inputs, target_crop=base_top_crop, artifacts=artifacts, lang=lang)

    # 4. Real SHAP calculation for modified top crop
    mod_top_crop = mod_pred['top_crop']
    mod_exp = explain_prediction(modified_inputs, target_crop=mod_top_crop, artifacts=artifacts, lang=lang)

    # Also compute SHAP for base crop under modified conditions to see why it lost or gained score
    mod_exp_base_crop = explain_prediction(modified_inputs, target_crop=base_top_crop, artifacts=artifacts, lang=lang)

    crop_changed = (base_top_crop != mod_top_crop)

    # Calculate input parameter deltas
    input_deltas = []
    for feat in FEATURE_NAMES:
        b_val = float(base_inputs[feat])
        m_val = float(modified_inputs[feat])
        diff = m_val - b_val
        if abs(diff) > 1e-4:
            meta = FEATURE_METADATA[feat]
            input_deltas.append({
                'feature': feat,
                'name': meta['name'],
                'unit': meta['unit'],
                'base': b_val,
                'modified': m_val,
                'diff': diff,
                'pct_change': (diff / b_val * 100) if b_val != 0 else 0.0
            })

    # Calculate SHAP contribution deltas for the target crop
    base_shap_map = {c['feature']: c['shap_value'] for c in base_exp['contributions']}
    mod_shap_map = {c['feature']: c['shap_value'] for c in mod_exp['contributions']}

    shap_deltas = []
    for feat in FEATURE_NAMES:
        b_shap = base_shap_map.get(feat, 0.0)
        m_shap = mod_shap_map.get(feat, 0.0)
        diff_shap = m_shap - b_shap
        meta = FEATURE_METADATA[feat]
        shap_deltas.append({
            'feature': feat,
            'name': meta['name'],
            'base_shap': b_shap,
            'mod_shap': m_shap,
            'delta_shap': diff_shap,
            'abs_delta': abs(diff_shap)
        })

    shap_deltas.sort(key=lambda x: x['abs_delta'], reverse=True)

    # Generate narrative
    narrative = _build_simulator_narrative(
        base_top_crop=base_top_crop,
        mod_top_crop=mod_top_crop,
        base_score=base_pred['confidence'],
        mod_score=mod_pred['confidence'],
        crop_changed=crop_changed,
        input_deltas=input_deltas,
        top_shap_shifts=shap_deltas[:3],
        lang=lang
    )

    return {
        'success': True,
        'base_prediction': base_pred,
        'modified_prediction': mod_pred,
        'base_explanation': base_exp,
        'modified_explanation': mod_exp,
        'mod_exp_base_crop': mod_exp_base_crop,
        'crop_changed': crop_changed,
        'input_deltas': input_deltas,
        'shap_deltas': shap_deltas,
        'narrative_summary': narrative
    }


def _build_simulator_narrative(
    base_top_crop: str,
    mod_top_crop: str,
    base_score: float,
    mod_score: float,
    crop_changed: bool,
    input_deltas: List[Dict[str, Any]],
    top_shap_shifts: List[Dict[str, Any]],
    lang: str = "en"
) -> str:
    """Compose plain-language agronomic analysis of what caused the simulation shift."""
    base_crop_disp = get_crop_display(base_top_crop, lang)
    mod_crop_disp = get_crop_display(mod_top_crop, lang)

    if lang == "kn":
        if crop_changed:
            msg = (
                f"🔄 **ಶಿಫಾರಸು ಬದಲಾಗಿದೆ:** ಕ್ಷೇತ್ರ ನಿಯತಾಂಕಗಳಲ್ಲಿನ ಬದಲಾವಣೆಯು ಮಾದರಿಯ ಶಿಫಾರಸನ್ನು "
                f"**{base_crop_disp}** (ವಿಶ್ವಾಸ: {base_score*100:.1f}%) ಇಂದ "
                f"**{mod_crop_disp}** (ವಿಶ್ವಾಸ: {mod_score*100:.1f}%) ಗೆ ಬದಲಿಸಿದೆ.\n\n"
            )
        else:
            diff_score = (mod_score - base_score) * 100
            direction = "ಹೆಚ್ಚಿಸಿದೆ" if diff_score >= 0 else "ಕಡಿಮೆ ಮಾಡಿದೆ"
            msg = (
                f"🎯 **ಅದೇ ಬೆಳೆ ಶಿಫಾರಸು ಮುಂದುವರಿದಿದೆ:** ಮುಖ್ಯ ಶಿಫಾರಸು **{base_crop_disp}** ಆಗಿಯೇ ಉಳಿದಿದೆ, "
                f"ಆದರೆ ಮಾದರಿ ವಿಶ್ವಾಸಾರ್ಹತೆ ಸ್ಕೋರ್ {abs(diff_score):.1f}% ನಷ್ಟು {direction} "
                f"({base_score*100:.1f}% -> {mod_score*100:.1f}%).\n\n"
            )

        msg += "**ಪ್ರಮುಖ ಪ್ರಭಾವ ಬೀರಿದ ಅಂಶಗಳು:**\n"
        for shift in top_shap_shifts:
            feat_kn = t(f"feat_{shift['feature']}", 'kn')
            impact = "ಹೆಚ್ಚಳ" if shift['delta_shap'] > 0 else "ಇಳಿಕೆ"
            msg += f"- {feat_kn}: SHAP ಪ್ರಭಾವ {abs(shift['delta_shap']*100):.1f}% ನಷ್ಟು {impact}\n"

    else:
        if crop_changed:
            msg = (
                f"🔄 **Recommendation Shifted:** Altering the field parameters caused the AI model to transition its recommendation from "
                f"**{base_crop_disp}** ({base_score*100:.1f}% confidence) to **{mod_crop_disp}** ({mod_score*100:.1f}% confidence).\n\n"
            )
        else:
            diff_score = (mod_score - base_score) * 100
            direction = "increased" if diff_score >= 0 else "decreased"
            msg = (
                f"🎯 **Recommendation Maintained:** **{base_crop_disp}** remains the top recommended crop, "
                f"with the model confidence score {direction} by {abs(diff_score):.1f} percentage points "
                f"({base_score*100:.1f}% -> {mod_score*100:.1f}%).\n\n"
            )

        msg += "**Key Driving Factors (SHAP Shifts):**\n"
        for shift in top_shap_shifts:
            impact = "increased positive pull" if shift['delta_shap'] > 0 else "reduced support"
            msg += f"- **{shift['name']}**: {impact} by {abs(shift['delta_shap']*100):.1f} percentage points.\n"

    return msg
