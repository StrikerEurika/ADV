import sys
import os
import shutil
import glob
import torch
import numpy as np
import gradio as gr
from huggingface_hub import snapshot_download

# 1. Tell Python to look inside the cloned Spark-TTS folder
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_path = os.path.join(current_dir, "Spark-TTS")

if os.path.exists(repo_path):
    sys.path.insert(0, repo_path) 
else:
    sys.path.insert(0, "/app/Spark-TTS") 

from cli.SparkTTS import SparkTTS

# 2. Dynamic Paths
if os.path.exists("/app"):
    BASE_DIR = "/app/models"
    SERVER_NAME = "0.0.0.0" 
else:
    BASE_DIR = "./models"
    SERVER_NAME = "127.0.0.1" 

KHMER_DIR = os.path.join(BASE_DIR, "khmer-sparktts-0.5b")
BASE_MODEL_DIR = os.path.join(BASE_DIR, "Spark-TTS-0.5B")
MERGED_DIR = os.path.join(BASE_DIR, "khmer-merged")

if not os.path.exists(KHMER_DIR):
    snapshot_download('mondolreal/khmer-sparktts-0.5b', local_dir=KHMER_DIR)
if not os.path.exists(BASE_MODEL_DIR):
    snapshot_download('SparkAudio/Spark-TTS-0.5B', local_dir=BASE_MODEL_DIR)

if not os.path.exists(MERGED_DIR):
    shutil.copytree(BASE_MODEL_DIR, MERGED_DIR)
    shutil.rmtree(os.path.join(MERGED_DIR, "LLM"))
    shutil.copytree(KHMER_DIR, os.path.join(MERGED_DIR, "LLM"))

print("Loading model...")
model = SparkTTS(MERGED_DIR, device="cpu")

# --- Find ANY wav file in the repo to use as default ---
wav_files = glob.glob(os.path.join(repo_path, "**", "*.wav"), recursive=True)
default_audio_path = wav_files[0] if wav_files else None

default_text = "Some call me nature, others call me mother nature."
text_files = glob.glob(os.path.join(repo_path, "**", "prompt_text.txt"), recursive=True)
if text_files:
    with open(text_files[0], "r", encoding="utf-8") as f:
        default_text = f.read().strip()

print(f"Default Audio Found: {default_audio_path}")
print(f"Default Text Found: {default_text}")

def synthesize(target_text, ref_audio, ref_text):
    if not target_text.strip(): 
        return None
    
    # FALLBACK: If Gradio passed None, use the default file we found
    if not ref_audio:
        ref_audio = default_audio_path
        
    if not ref_audio or not os.path.exists(str(ref_audio)):
        print("Error: No valid reference audio file found.")
        return None
        
    if not ref_text.strip():
        ref_text = default_text

    try:
        print(f"\n--- Generating ---")
        print(f"Target Text: {target_text}")
        print(f"Reference Text: {ref_text}")
        print(f"Using Audio: {ref_audio}")
        
        wav = model.inference(
            target_text, 
            prompt_text=ref_text, 
            prompt_speech_path=ref_audio
        )
        
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
            
        if wav.ndim > 1:
            wav = wav.squeeze()
            
        wav_int16 = (wav * 32767).astype(np.int16)
        duration = len(wav_int16) / 16000
        print(f"Generated {duration:.2f} seconds of audio.")
        
        return (16000, wav_int16)
    except Exception as e:
        print(f"Generation Error: {e}")
        return None

demo = gr.Interface(
    fn=synthesize, 
    inputs=[
        gr.Textbox(label="Khmer Text to Synthesize", lines=3, value="សួស្តី! តើអ្នកសុខសប្បាយទេ?"),
        gr.Audio(label="Reference Voice", type="filepath", value=default_audio_path),
        gr.Textbox(label="Reference Text", lines=2, value=default_text)
    ], 
    outputs=gr.Audio(label="Generated Audio"),
    title="Khmer Spark-TTS"
)

if __name__ == "__main__":
    demo.launch(server_name=SERVER_NAME, server_port=7860, share=False)