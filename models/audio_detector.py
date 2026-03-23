import torch
from transformers import pipeline
import librosa
import numpy as np

def load_audio_model(model_path=None, device='cpu'):
    """
    Instantiates the Hugging Face pipeline for Audio Deepfake classification.
    """
    device_id = 0 if getattr(device, 'type', 'cpu') == 'cuda' else -1
    
    print("Loading pre-trained Audio Deepfake Detection model from Hugging Face...")
    # Using MelodyMachine/Deepfake-audio-detection-V2
    pipe = pipeline("audio-classification", model="MelodyMachine/Deepfake-audio-detection-V2", device=device_id)
    return pipe

def predict_audio(pipe, audio_path: str, device='cpu'):
    """
    Runs inference on an audio file using the HF pipeline.
    Returns:
    - is_fake (bool): True if classified as Fake
    - confidence (float): Probability of the predicted class
    """
    # Most Wav2Vec2 models expect 16000 Hz sample rate
    TARGET_SR = 16000
    
    # Load and resample audio
    speech, _ = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    
    # Run pipeline inference
    results = pipe(speech)
    
    # Results is typically a list of dicts, sorted by score descending:
    # [{'label': 'spoof', 'score': 0.99}, {'label': 'bonafide', 'score': 0.01}]
    # Note: For audio deepfakes, 'spoof' or 'fake' indicates manipulated, 'bonafide' or 'real' indicates authentic
    top_result = results[0]
    label = top_result['label'].lower()
    confidence = top_result['score']
    
    # Check for keywords indicating a fake
    fake_keywords = ['spoof', 'fake', 'ai', 'synthetic']
    is_fake = any(keyword in label for keyword in fake_keywords)
    
    return is_fake, confidence
