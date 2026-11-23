"""
Soil Report OCR module for FarmExplain.
Extracts Nitrogen (N), Phosphorus (P), Potassium (K), and pH from uploaded Soil Health Card images or PDFs.
Requires farmer confirmation before any model inference is executed.
"""

import io
import re
from typing import Dict, Any, Tuple, Optional
from PIL import Image
import pytesseract
from pypdf import PdfReader


def extract_soil_parameters_from_file(
    file_bytes: bytes,
    filename: str
) -> Dict[str, Any]:
    """
    Extract soil parameters from uploaded image or PDF file.

    Returns:
        dict: {
            'success': bool,
            'raw_text': str,
            'extracted_values': Dict[str, Optional[float]],
            'missing_fields': List[str],
            'notes': str
        }
    """
    filename_lower = filename.lower()
    raw_text = ""
    error_msg = None

    try:
        if filename_lower.endswith('.pdf'):
            raw_text = _extract_text_from_pdf(file_bytes)
            # If PDF text is empty (scanned image inside PDF), note it
            if not raw_text.strip():
                raw_text = "PDF contained scanned images without extractable embedded text. Please enter values manually."
        elif filename_lower.endswith(('.txt', '.text', '.log', '.csv')):
            raw_text = file_bytes.decode('utf-8', errors='ignore')
        else:
            raw_text = _extract_text_from_image(file_bytes)
    except Exception as e:
        error_msg = str(e)
        raw_text = f"OCR Processing Notice: {error_msg}"

    extracted_values = _parse_soil_values_from_text(raw_text)

    # Check which fields were found
    expected_fields = ['N', 'P', 'K', 'ph']
    missing_fields = [f for f in expected_fields if extracted_values.get(f) is None]

    success = (len(missing_fields) < len(expected_fields))

    return {
        'success': success,
        'raw_text': raw_text[:2000], # Cap text preview
        'extracted_values': extracted_values,
        'missing_fields': missing_fields,
        'error': error_msg
    }


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract embedded text from PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text_chunks = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_chunks.append(page_text)
    return "\n".join(text_chunks)


def _extract_text_from_image(file_bytes: bytes) -> str:
    """Extract text from image using Tesseract OCR."""
    image = Image.open(io.BytesIO(file_bytes))
    # Convert to grayscale and improve contrast for OCR
    gray_image = image.convert('L')
    text = pytesseract.image_to_string(gray_image)
    return text


def _parse_soil_values_from_text(text: str) -> Dict[str, Optional[float]]:
    """Parse Nitrogen, Phosphorus, Potassium, and pH values using flexible regex patterns."""
    extracted = {
        'N': None,
        'P': None,
        'K': None,
        'ph': None
    }

    if not text:
        return extracted

    # Regex patterns for Indian Soil Health Card formats
    # Nitrogen: "Nitrogen: 85", "Available N: 85 kg/ha", "N : 85"
    n_match = re.search(r'(?:nitrogen|avail(?:able)?\s*n|n\b)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
    if n_match:
        try:
            val = float(n_match.group(1))
            if 0 <= val <= 250:
                extracted['N'] = val
        except ValueError:
            pass

    # Phosphorus: "Phosphorus: 42", "Available P: 42 kg/ha", "P2O5: 42", "P : 42"
    p_match = re.search(r'(?:phosphorus|avail(?:able)?\s*p|p2o5|p\b)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
    if p_match:
        try:
            val = float(p_match.group(1))
            if 0 <= val <= 250:
                extracted['P'] = val
        except ValueError:
            pass

    # Potassium: "Potassium: 43", "Available K: 43 kg/ha", "K2O: 43", "K : 43"
    k_match = re.search(r'(?:potassium|avail(?:able)?\s*k|k2o|k\b)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
    if k_match:
        try:
            val = float(k_match.group(1))
            if 0 <= val <= 350:
                extracted['K'] = val
        except ValueError:
            pass

    # pH: "Soil pH: 6.5", "pH : 6.5", "pH Value: 7.2"
    ph_match = re.search(r'(?:soil\s*ph|ph\s*value|ph\b)\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
    if ph_match:
        try:
            val = float(ph_match.group(1))
            if 3.0 <= val <= 10.5:
                extracted['ph'] = val
        except ValueError:
            pass

    return extracted
