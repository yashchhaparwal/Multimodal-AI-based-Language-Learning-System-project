import os
import sys

# Add ffmpeg to PATH for pydub check
ffmpeg_path = os.path.abspath(os.path.join("ffmpeg_bin", "ffmpeg-8.0.1-essentials_build", "bin"))
if os.path.exists(ffmpeg_path):
    os.environ["PATH"] += os.pathsep + ffmpeg_path
    print(f"Added ffmpeg to PATH: {ffmpeg_path}")
else:
    print("WARNING: ffmpeg path not found!")

try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("TensorFlow not found")

try:
    import whisper
    print("Whisper imported")
except ImportError:
    print("Whisper not found")

try:
    from model_utils import GermanTranslator
    print("GermanTranslator imported")
    
    # Check if model files exist
    if os.path.exists("GerTran.keras") and os.path.exists("source_vocab_re.json") and os.path.exists("target_vocab_re.json"):
        print("Model files found.")
        # We won't load the full model here to save time/memory, but we could if needed.
        # translator = GermanTranslator("GerTran.keras", "source_vocab_re.json", "target_vocab_re.json")
        # print("Model loaded successfully")
    else:
        print("Missing model files!")
        
except Exception as e:
    print(f"Error importing model_utils: {e}")

# pydub check removed

print("Verification complete.")
