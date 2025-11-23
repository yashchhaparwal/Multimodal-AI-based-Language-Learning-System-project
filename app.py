import os
import sys
import locale
import builtins
import io

# Force UTF-8 encoding for the entire app to fix Windows issues
os.environ["PYTHONUTF8"] = "1"
def getpreferredencoding(do_setlocale=True):
    return "utf-8"
locale.getpreferredencoding = getpreferredencoding
if hasattr(locale, 'getencoding'):
    locale.getencoding = lambda: "utf-8"

import codecs
# Monkeypatch codecs.open
original_codecs_open = codecs.open
def utf8_codecs_open(*args, **kwargs):
    if 'encoding' not in kwargs:
        kwargs['encoding'] = 'utf-8'
    return original_codecs_open(*args, **kwargs)
codecs.open = utf8_codecs_open

# Monkeypatch open globally to force utf-8
original_open = builtins.open
def utf8_open(*args, **kwargs):
    # Check if encoding is already provided in kwargs
    if 'encoding' in kwargs:
        return original_open(*args, **kwargs)
    
    # Check if encoding is provided positionally (4th argument, index 3)
    if len(args) >= 4:
        return original_open(*args, **kwargs)
        
    mode = kwargs.get('mode', 'r')
    if len(args) > 1:
        mode = args[1]
    
    if 'b' not in mode:
        kwargs['encoding'] = 'utf-8'
        
    # Debug print
    # print(f"Opening: {args[0]}, Mode: {mode}, Encoding: {kwargs.get('encoding')}")
    return original_open(*args, **kwargs)

builtins.open = utf8_open
io.open = utf8_open

import pandas as pd
# Monkeypatch pandas.read_csv to force utf-8
original_read_csv = pd.read_csv
def utf8_read_csv(*args, **kwargs):
    # Debug print
    # print(f"Reading CSV: {args[0]}, Encoding: {kwargs.get('encoding')}")
    if 'encoding' not in kwargs:
        kwargs['encoding'] = 'utf-8'
    else:
        # Force UTF-8 even if specified otherwise (aggressive fix)
        kwargs['encoding'] = 'utf-8'
    return original_read_csv(*args, **kwargs)
pd.read_csv = utf8_read_csv

import streamlit as st
import numpy as np
import whisper
import tempfile
from gtts import gTTS
import epitran
import editdistance
from jiwer import wer
import io as _io 

# Add ffmpeg to PATH
# Update path to point to the bin folder inside the extracted directory
ffmpeg_path = os.path.abspath(os.path.join("ffmpeg_bin", "ffmpeg-8.0.1-essentials_build", "bin"))
if os.path.exists(ffmpeg_path):
    os.environ["PATH"] += os.pathsep + ffmpeg_path

# Import our custom model utility
from model_utils import GermanTranslator

# Page Config
st.set_page_config(page_title="Whisper German Translator", page_icon="🇩🇪", layout="wide")

# --- Caching Resources ---

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource
def load_translator():
    return GermanTranslator(
        model_path="GerTran.keras",
        source_vocab_path="source_vocab_re.json",
        target_vocab_path="target_vocab_re.json"
    )

@st.cache_resource
def load_epitran():
    return epitran.Epitran('deu-Latn')

# --- Helper Functions ---

def text_to_ipa(text, epi_instance):
    # Clean text
    text = text.replace("[start]", "").replace("[end]", "").strip()
    return epi_instance.transliterate(text)

def generate_tts(text):
    text = text.replace("[start]", "").replace("[end]", "").strip()
    if not text:
        return None
    tts = gTTS(text=text, lang='de')
    fp = _io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp

def calculate_per(ref_ipa, hyp_ipa):
    r = "".join(ref_ipa.split())
    h = "".join(hyp_ipa.split())
    if len(r) == 0:
        return 1.0 if len(h) > 0 else 0.0
    dist = editdistance.eval(r, h)
    return dist / max(1, len(r))

def save_uploaded_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

# --- Main App ---

st.title("🇩🇪 Learn how to speak German")
st.markdown("Translate English to German and practice your pronunciation!")

# Load models
with st.spinner("Loading models..."):
    whisper_model = None
    translator = None
    epi = None
    
    try:
        whisper_model = load_whisper_model()
    except Exception as e:
        st.error(f"Error loading Whisper: {e}")
        st.stop()
        
    try:
        translator = load_translator()
    except Exception as e:
        st.error(f"Error loading Translator: {e}")
        st.stop()
        
    try:
        epi = load_epitran()
    except Exception as e:
        import traceback
        st.error(f"Error loading Epitran: {e}")
        st.code(traceback.format_exc())
        st.stop()

# Tabs
tab1, tab2 = st.tabs(["Translate", "Practice"])

# --- Tab 1: Translate ---
with tab1:
    st.header("English to German Translation")
    
    # Initialize session state for english text if not exists
    if 'english_text' not in st.session_state:
        st.session_state['english_text'] = ""

    input_method = st.radio("Input Method", ["Text", "Audio"], horizontal=True)
    
    if input_method == "Text":
        st.session_state['english_text'] = st.text_area("Enter English Text", value=st.session_state['english_text'], height=100)
    else:
        st.markdown("### Record or Upload Audio")
        col_audio1, col_audio2 = st.columns(2)
        
        with col_audio1:
            audio_input = st.audio_input("Record English Audio")
        
        with col_audio2:
            uploaded_audio = st.file_uploader("Upload Audio File", type=["wav", "mp3", "m4a"])
            
        # Determine which audio source to use
        audio_source = audio_input if audio_input else uploaded_audio
        
        if audio_source:
            st.audio(audio_source)
            if st.button("Transcribe Audio"):
                with st.spinner("Transcribing..."):
                    # Save to temp file for Whisper
                    suffix = os.path.splitext(audio_source.name)[1] if hasattr(audio_source, 'name') else ".wav"
                    if not suffix: suffix = ".wav"
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                        tmp_file.write(audio_source.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        result = whisper_model.transcribe(tmp_path, language="en")
                        st.session_state['english_text'] = result["text"]
                        st.success("Transcription Complete!")
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")
                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                            
        if st.session_state['english_text']:
            st.text_area("Transcribed Text", value=st.session_state['english_text'], disabled=True)

    if st.button("Translate"):
        english_text = st.session_state['english_text']
        if english_text.strip():
            with st.spinner("Translating..."):
                # 1. Translate
                german_translation = translator.decode_sequence(english_text)
                clean_german = german_translation.replace("[start]", "").replace("[end]", "").strip()
                
                # 2. IPA
                ipa_text = text_to_ipa(clean_german, epi)
                
                # 3. TTS
                tts_audio = generate_tts(clean_german)
                
                # Display Results
                st.subheader("Result")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**German Translation:**")
                    st.info(clean_german)
                
                with col2:
                    st.markdown("**IPA Pronunciation:**")
                    st.code(ipa_text)
                
                if tts_audio:
                    st.markdown("**Listen to Pronunciation:**")
                    st.audio(tts_audio, format="audio/mp3")
                    
                # Store in session state for Practice tab
                st.session_state['last_translation'] = clean_german
                st.session_state['last_ipa'] = ipa_text
        else:
            st.warning("Please enter some text or record/upload audio first.")

# --- Tab 2: Practice ---
with tab2:
    st.header("Pronunciation Practice")
    
    if 'last_translation' in st.session_state:
        target_text = st.session_state['last_translation']
        target_ipa = st.session_state['last_ipa']
        
        st.markdown(f"**Target Text:** {target_text}")
        st.markdown(f"**Target IPA:** `{target_ipa}`")
        
        st.markdown("---")
        st.markdown("### Record your pronunciation")
        
        practice_audio = st.audio_input("Record yourself speaking the German text above")
        
        if practice_audio:
            st.audio(practice_audio)
            
            if st.button("Analyze Pronunciation"):
                with st.spinner("Analyzing..."):
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                        tmp_file.write(practice_audio.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Transcribe with Whisper (German)
                    result = whisper_model.transcribe(tmp_path, language="de")
                    user_transcript = result["text"]
                    
                    # Generate IPA for user transcript
                    user_ipa = text_to_ipa(user_transcript, epi)
                    
                    # Calculate Metrics
                    per = calculate_per(target_ipa, user_ipa)
                    wer_val = wer(target_text, user_transcript)
                    score = max(0.0, 1.0 - per) * 100.0
                    
                    # Display Results
                    st.subheader("Analysis Results")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Pronunciation Score", f"{score:.1f}%")
                        st.metric("Phone Error Rate (PER)", f"{per:.3f}")
                    with col2:
                        st.metric("Word Error Rate (WER)", f"{wer_val:.3f}")
                    
                    st.markdown("**Your Transcript:**")
                    st.text(user_transcript)
                    
                    st.markdown("**Your IPA:**")
                    st.code(user_ipa)
                    
                    os.remove(tmp_path)
                    
    else:
        st.info("Please translate something in the 'Translate' tab first to practice it!")
