#!/usr/bin/env python3
"""
Test amplitude bias in dysarthria detection model
"""

import torch
import torchaudio
from load_best_model import load_best_model, predict_audio_file
import numpy as np
import os
import warnings

def test_amplitude_bias():
    """Test how audio amplitude affects predictions"""
    
    print("🔊 TESTING AMPLITUDE BIAS")
    print("=" * 50)
    
    model, processor = load_best_model()
    if model is None:
        return
    
    # Test with your recording at different amplitudes
    test_file = "torgo-dataset/NewRecording3.wav"  # The one you said sounds normal
    
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return
    
    print(f"📄 Testing: {os.path.basename(test_file)}")
    print("(The recording you said sounds normal but model predicted dysarthria)")
    
    # Load original audio
    warnings.filterwarnings("ignore", category=UserWarning)
    waveform, sample_rate = torchaudio.load(test_file)
    
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    original_rms = torch.sqrt(torch.mean(waveform**2)).item()
    original_peak = torch.max(torch.abs(waveform)).item()
    
    print(f"\n📊 Original Audio Stats:")
    print(f"   RMS Energy: {original_rms:.6f}")
    print(f"   Peak Amplitude: {original_peak:.6f}")
    
    # Test at different amplitude levels
    amplitude_multipliers = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]  # Quiet to loud
    
    print(f"\n🧪 TESTING DIFFERENT AMPLITUDES:")
    print("-" * 60)
    print("Multiplier | RMS Energy | Peak Amp | Prediction    | Confidence")
    print("-" * 60)
    
    results = []
    for multiplier in amplitude_multipliers:
        # Create amplified version
        amplified_waveform = waveform * multiplier
        
        # Clip to prevent distortion
        amplified_waveform = torch.clamp(amplified_waveform, -1.0, 1.0)
        
        # Calculate new stats
        new_rms = torch.sqrt(torch.mean(amplified_waveform**2)).item()
        new_peak = torch.max(torch.abs(amplified_waveform)).item()
        
        # Save temporary file
        temp_file = f"temp_amplified_{multiplier:.1f}x.wav"
        
        # Resample to 16kHz for consistency
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            amplified_waveform = resampler(amplified_waveform)
            sample_rate_use = 16000
        else:
            sample_rate_use = sample_rate
            
        torchaudio.save(temp_file, amplified_waveform, sample_rate_use)
        
        # Make prediction
        warnings.filterwarnings("ignore", category=UserWarning)
        result = predict_audio_file(model, processor, temp_file)
        
        if result:
            prediction = result['prediction']
            confidence = result['confidence']
            
            # Format for display
            pred_short = "Dysarthria" if prediction == 'with_dysarthria' else "Healthy"
            
            print(f"{multiplier:8.1f}x | {new_rms:10.6f} | {new_peak:8.6f} | {pred_short:13s} | {confidence:.3f}")
            
            results.append({
                'multiplier': multiplier,
                'rms': new_rms,
                'peak': new_peak,
                'prediction': prediction,
                'confidence': confidence
            })
        
        # Clean up temp file
        if os.path.exists(temp_file):
            os.remove(temp_file)
    
    # Analysis
    print(f"\n📊 ANALYSIS:")
    print("-" * 30)
    
    dysarthria_predictions = [r for r in results if r['prediction'] == 'with_dysarthria']
    healthy_predictions = [r for r in results if r['prediction'] == 'without_dysarthria']
    
    if dysarthria_predictions:
        avg_rms_dys = np.mean([r['rms'] for r in dysarthria_predictions])
        print(f"Average RMS for Dysarthria predictions: {avg_rms_dys:.6f}")
    
    if healthy_predictions:
        avg_rms_healthy = np.mean([r['rms'] for r in healthy_predictions])
        print(f"Average RMS for Healthy predictions: {avg_rms_healthy:.6f}")
    
    # Check for bias pattern
    print(f"\n💡 BIAS DETECTION:")
    low_amp_results = [r for r in results if r['rms'] < 0.05]  # Low amplitude
    high_amp_results = [r for r in results if r['rms'] > 0.1]   # High amplitude
    
    if low_amp_results:
        low_amp_dysarthria = sum(1 for r in low_amp_results if r['prediction'] == 'with_dysarthria')
        print(f"Low amplitude samples: {low_amp_dysarthria}/{len(low_amp_results)} predicted as dysarthria")
    
    if high_amp_results:
        high_amp_dysarthria = sum(1 for r in high_amp_results if r['prediction'] == 'with_dysarthria')
        print(f"High amplitude samples: {high_amp_dysarthria}/{len(high_amp_results)} predicted as dysarthria")
    
    # Recommendation
    print(f"\n🎯 CONCLUSION:")
    if len(dysarthria_predictions) > len(healthy_predictions):
        print("⚠️  BIAS CONFIRMED: Model prefers to predict dysarthria")
        print("🔧 Try recording with higher volume/amplitude")
    else:
        print("✅ Amplitude adjustment helps - use louder recordings")

if __name__ == "__main__":
    test_amplitude_bias()