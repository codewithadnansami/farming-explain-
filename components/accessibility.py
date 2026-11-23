"""
Farmer Accessibility component for FarmExplain.
Provides browser Speech Synthesis (Read-Aloud) and browser Speech Recognition (Voice Input)
using standard HTML5 Web Speech APIs with friendly fallbacks.
"""

import streamlit as st
import streamlit.components.v1 as components
import json


def render_voice_reader(
    text_to_read: str,
    button_label: str = "🔊 Read Recommendation Aloud",
    lang: str = "en"
):
    """Render a browser-native text-to-speech button using Web Speech Synthesis API."""
    safe_text = json.dumps(text_to_read)
    speech_lang = "kn-IN" if lang == "kn" else "en-IN"

    html_code = f"""
    <div style="margin: 12px 0;">
        <button id="speakBtn" style="
            background-color: #226943;
            color: #FFFFFF;
            border: 1px solid #14412B;
            border-radius: 8px;
            padding: 8px 18px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 8px;
            transition: all 0.2s ease;
        ">
            {button_label}
        </button>
        <span id="speechStatus" style="margin-left: 10px; font-size: 12px; color: #67776C;"></span>
    </div>

    <script>
    const speakBtn = document.getElementById('speakBtn');
    const speechStatus = document.getElementById('speechStatus');
    const text = {safe_text};
    const langCode = '{speech_lang}';

    speakBtn.addEventListener('click', function() {{
        if (!('speechSynthesis' in window)) {{
            speechStatus.innerText = 'Speech synthesis is not supported in this browser.';
            return;
        }}

        if (window.speechSynthesis.speaking) {{
            window.speechSynthesis.cancel();
            speakBtn.style.backgroundColor = '#226943';
            speechStatus.innerText = 'Stopped.';
            return;
        }}

        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = langCode;
        utterance.rate = 0.95;
        utterance.pitch = 1.0;

        utterance.onstart = function() {{
            speakBtn.style.backgroundColor = '#14412B';
            speechStatus.innerText = 'Reading aloud... (Click to stop)';
        }};

        utterance.onend = function() {{
            speakBtn.style.backgroundColor = '#226943';
            speechStatus.innerText = '';
        }};

        utterance.onerror = function(event) {{
            speakBtn.style.backgroundColor = '#226943';
            speechStatus.innerText = 'Audio feedback unavailable or finished.';
        }};

        window.speechSynthesis.speak(utterance);
    }});
    </script>
    """
    components.html(html_code, height=55)


def render_voice_input_widget(lang: str = "en"):
    """
    Render a browser speech recognition microphone widget.
    Allows farmers to speak parameters and parses values.
    """
    speech_lang = "kn-IN" if lang == "kn" else "en-IN"
    title_text = "🎙️ Voice Input (Microphone)" if lang == 'en' else "🎙️ ಧ್ವನಿ ಇನ್ಪುಟ್ (ಮೈಕ್ರೊಫೋನ್)"
    btn_start = "Start Speaking" if lang == 'en' else "ಮಾತನಾಡಲು ಪ್ರಾರಂಭಿಸಿ"
    btn_stop = "Stop Listening" if lang == 'en' else "ನಿಲ್ಲಿಸಿ"

    html_code = f"""
    <div style="background-color: #EFF7EF; border: 1px solid #DAE6DB; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px;">
        <div style="font-weight: 600; font-size: 14px; color: #226943; margin-bottom: 8px;">
            {title_text}
        </div>
        <p style="font-size: 12px; color: #67776C; margin: 0 0 10px 0;">
            Speak soil readings or weather in one sentence. Example: <i>"Nitrogen 90, Phosphorus 42, Potassium 43, Temperature 25, Humidity 80, pH 6.5, Rainfall 200"</i>
        </p>
        <button id="micBtn" style="
            background-color: #226943;
            color: #FFFFFF;
            border: none;
            border-radius: 6px;
            padding: 6px 14px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
        ">
            🎤 {btn_start}
        </button>
        <span id="micStatus" style="margin-left: 10px; font-size: 12px; color: #233027;">Ready</span>
        <div id="transcriptBox" style="margin-top: 10px; padding: 8px; background: #FFFFFF; border: 1px solid #DAE6DB; border-radius: 6px; font-size: 12.5px; color: #233027; min-height: 28px;">
            (Recognized speech will appear here...)
        </div>
    </div>

    <script>
    const micBtn = document.getElementById('micBtn');
    const micStatus = document.getElementById('micStatus');
    const transcriptBox = document.getElementById('transcriptBox');

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {{
        micStatus.innerText = 'Speech recognition not supported in this browser. Please use keyboard input.';
        micBtn.disabled = true;
        micBtn.style.opacity = '0.5';
    }} else {{
        const recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = true;
        recognition.lang = '{speech_lang}';

        let isListening = false;

        micBtn.addEventListener('click', function() {{
            if (isListening) {{
                recognition.stop();
                return;
            }}

            try {{
                recognition.start();
                isListening = true;
                micBtn.innerText = '⏹️ {btn_stop}';
                micBtn.style.backgroundColor = '#E0AE4B';
                micStatus.innerText = 'Listening to your voice...';
            }} catch(e) {{
                console.error(e);
            }}
        }});

        recognition.onresult = function(event) {{
            let interimTranscript = '';
            let finalTranscript = '';

            for (let i = event.resultIndex; i < event.results.length; ++i) {{
                if (event.results[i].isFinal) {{
                    finalTranscript += event.results[i][0].transcript;
                }} else {{
                    interimTranscript += event.results[i][0].transcript;
                }}
            }}

            transcriptBox.innerText = finalTranscript || interimTranscript;
        }};

        recognition.onerror = function(event) {{
            isListening = false;
            micBtn.innerText = '🎤 {btn_start}';
            micBtn.style.backgroundColor = '#226943';
            micStatus.innerText = 'Microphone notice: ' + (event.error || 'Stopped');
        }};

        recognition.onend = function() {{
            isListening = false;
            micBtn.innerText = '🎤 {btn_start}';
            micBtn.style.backgroundColor = '#226943';
            micStatus.innerText = 'Speech recognized. You can enter or confirm values in the form.';
        }};
    }}
    </script>
    """
    components.html(html_code, height=140)
