#!/usr/bin/env python3
"""
Load and use the best trained dysarthria detection model (Epoch 3)
================================================================

This script loads your best performing model from epoch 3 with:
- 98.08% accuracy
- 98.01% F1 score  
- 99.1% precision
- 96.9% recall
"""

import torch
import torchaudio
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
import os

def load_best_model():
    """Load the best performing model (epoch 3)"""
    
    # Model paths
    model_dir = "./wav2vec2-dysarthria-final"
    best_checkpoint = "./wav2vec2-dysarthria-final/checkpoint-1275"  # Epoch 3 model
    
    print("🎯 LOADING BEST DYSARTHRIA DETECTION MODEL")
    print("=" * 60)
    print(f"📁 Model directory: {model_dir}")
    print(f"🏆 Best checkpoint: {best_checkpoint}")
    print(f"📊 Performance: 98.08% accuracy, 98.01% F1 score")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(best_checkpoint):
        print("❌ Best model checkpoint not found!")
        print("Available checkpoints:")
        if os.path.exists(model_dir):
            for item in os.listdir(model_dir):
                if item.startswith("checkpoint-"):
                    print(f"   - {item}")
        return None, None
    
    # Load model and processor
    try:
        model = Wav2Vec2ForSequenceClassification.from_pretrained(best_checkpoint)
        processor = Wav2Vec2Processor.from_pretrained(best_checkpoint)
        
        # Set to evaluation mode
        model.eval()
        
        print("✅ Model loaded successfully!")
        print(f"📱 Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        
        return model, processor
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def predict_audio_file(model, processor, audio_path):
    """
    Predict dysarthria for a single audio file
    
    Args:
        model: Loaded Wav2Vec2 model
        processor: Loaded Wav2Vec2 processor
        audio_path (str): Path to audio file
        
    Returns:
        dict: Prediction results
    """
    try:
        # Load and preprocess audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # Process with processor
        inputs = processor(
            waveform.squeeze().numpy(), 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True
        )
        
        # Make prediction
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(predictions, dim=-1).item()
            confidence = predictions[0][predicted_class].item()
        
        # Interpret results
        labels = {0: "without_dysarthria", 1: "with_dysarthria"}
        result = {
            "prediction": labels[predicted_class],
            "confidence": confidence,
            "probabilities": {
                "without_dysarthria": predictions[0][0].item(),
                "with_dysarthria": predictions[0][1].item()
            }
        }
        
        return result
        
    except Exception as e:
        print(f"❌ Error processing audio file: {e}")
        return None

def main():
    """Main function to demonstrate model loading and usage"""
    
    # Load the best model
    model, processor = load_best_model()
    
    if model is None:
        print("Failed to load model. Exiting.")
        return
    
    print("\n🎤 READY FOR PREDICTIONS!")
    print("=" * 40)
    print("The model is now loaded and ready to use.")
    print("\nExample usage:")
    print("  result = predict_audio_file(model, processor, 'path/to/audio.wav')")
    print("  print(f'Prediction: {result['prediction']}')")
    print("  print(f'Confidence: {result['confidence']:.3f}')")
    
    # Example prediction (if you have a sample file)
    sample_files = [
        "torgo-dataset/F_Con/wav_arrayMic_FC01S01/wav_arrayMic_FC01S01_0001.wav",
        "torgo-dataset/F_Dys/wav_arrayMic_F01/wav_arrayMic_F01_0001.wav"
    ]
    
    print("\n🧪 TESTING WITH SAMPLE FILES:")
    print("=" * 40)
    
    for sample_file in sample_files:
        if os.path.exists(sample_file):
            print(f"\n📄 Testing: {sample_file}")
            result = predict_audio_file(model, processor, sample_file)
            if result:
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.3f}")
                print(f"   Probabilities: No dysarthria: {result['probabilities']['without_dysarthria']:.3f}, "
                      f"With dysarthria: {result['probabilities']['with_dysarthria']:.3f}")
            break
    else:
        print("No sample files found for testing.")
    
    return model, processor

if __name__ == "__main__":
    model, processor = main()