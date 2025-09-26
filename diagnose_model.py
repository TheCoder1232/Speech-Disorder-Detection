#!/usr/bin/env python3
"""
Diagnostic script to investigate model behavior
"""

import torch
import torchaudio
import numpy as np
from load_best_model import load_best_model, predict_audio_file
import os

def diagnose_audio_file(audio_path):
    """Analyze audio file properties"""
    try:
        waveform, sample_rate = torchaudio.load(audio_path)
        duration = waveform.shape[1] / sample_rate
        
        print(f"📄 File: {os.path.basename(audio_path)}")
        print(f"   Duration: {duration:.2f}s")
        print(f"   Sample rate: {sample_rate} Hz")
        print(f"   Channels: {waveform.shape[0]}")
        print(f"   Samples: {waveform.shape[1]:,}")
        print(f"   File size: {os.path.getsize(audio_path):,} bytes")
        
        # Check if audio is silent or has issues
        max_amplitude = torch.max(torch.abs(waveform)).item()
        mean_amplitude = torch.mean(torch.abs(waveform)).item()
        
        print(f"   Max amplitude: {max_amplitude:.6f}")
        print(f"   Mean amplitude: {mean_amplitude:.6f}")
        
        if max_amplitude < 0.001:
            print("   ⚠️  WARNING: Very low amplitude - might be silent!")
        
        # Check for NaN or inf values
        if torch.isnan(waveform).any():
            print("   ❌ WARNING: NaN values detected!")
        if torch.isinf(waveform).any():
            print("   ❌ WARNING: Infinite values detected!")
            
        return True
        
    except Exception as e:
        print(f"❌ Error analyzing {audio_path}: {e}")
        return False

def test_model_predictions():
    """Test model with detailed analysis"""
    
    print("🔍 DIAGNOSTIC MODE")
    print("=" * 50)
    
    # Load model
    model, processor = load_best_model()
    if model is None:
        return
    
    # Test files
    test_files = [
        "torgo-dataset/NewRecording2.wav",
        "torgo-dataset/NewRecording3.wav", 
        "torgo-dataset/F_Con/wav_arrayMic_FC01S01/wav_arrayMic_FC01S01_0001.wav",
        "torgo-dataset/F_Dys/wav_arrayMic_F04S02/wav_arrayMic_F04S02_0160.wav"
    ]
    
    for i, audio_path in enumerate(test_files):
        if not os.path.exists(audio_path):
            print(f"\n❌ File not found: {audio_path}")
            continue
            
        print(f"\n🧪 TEST {i+1}")
        print("-" * 30)
        
        # Analyze audio properties
        if not diagnose_audio_file(audio_path):
            continue
        
        # Get raw prediction details
        try:
            # Load audio manually to check preprocessing
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Show preprocessing steps
            print(f"\n🔄 PREPROCESSING:")
            print(f"   Original shape: {waveform.shape}")
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
                print(f"   After mono conversion: {waveform.shape}")
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)
                print(f"   After resampling: {waveform.shape}")
            
            # Truncate
            max_length = 160000
            if waveform.shape[1] > max_length:
                waveform = waveform[:, :max_length]
                print(f"   After truncation: {waveform.shape}")
            
            # Process with processor
            inputs = processor(
                waveform.squeeze().numpy(), 
                sampling_rate=16000, 
                return_tensors="pt", 
                padding=True,
                truncation=True,
                max_length=max_length
            )
            
            print(f"   Processor output shape: {inputs.input_values.shape}")
            print(f"   Input min/max: {inputs.input_values.min():.6f} / {inputs.input_values.max():.6f}")
            
            # Make prediction with detailed output
            model.eval()
            with torch.no_grad():
                outputs = model(**inputs)
                raw_logits = outputs.logits
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(predictions, dim=-1).item()
                confidence = predictions[0][predicted_class].item()
            
            print(f"\n📊 MODEL OUTPUT:")
            print(f"   Raw logits: {raw_logits[0].numpy()}")
            print(f"   Softmax probabilities: {predictions[0].numpy()}")
            print(f"   Predicted class: {predicted_class}")
            print(f"   Confidence: {confidence:.6f}")
            
            # Standard prediction for comparison
            result = predict_audio_file(model, processor, audio_path)
            print(f"\n🎯 STANDARD PREDICTION:")
            if result:
                print(f"   Prediction: {result['prediction']}")
                print(f"   Confidence: {result['confidence']:.6f}")
                print(f"   Without dysarthria: {result['probabilities']['without_dysarthria']:.6f}")
                print(f"   With dysarthria: {result['probabilities']['with_dysarthria']:.6f}")
            
        except Exception as e:
            print(f"❌ Error in detailed analysis: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_model_predictions()