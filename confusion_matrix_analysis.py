#!/usr/bin/env python3
"""
Confusion Matrix Analysis for Dysarthria Detection Model
=======================================================

This script generates detailed confusion matrix analysis for the trained
dysarthria detection model, including:
- Confusion matrix visualization
- Classification report
- Detailed per-class metrics
- ROC curve analysis
- Prediction confidence distribution
"""

import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.metrics import precision_recall_curve, average_precision_score
import pandas as pd
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
import os
from pathlib import Path
import json

class ConfusionMatrixAnalyzer:
    """Comprehensive confusion matrix and classification analysis"""
    
    def __init__(self, model_path="./wav2vec2-dysarthria-final/checkpoint-2125"):
        """
        Initialize the analyzer with trained model
        
        Args:
            model_path (str): Path to the best trained model checkpoint
        """
        self.model_path = model_path
        self.model = None
        self.processor = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_model(self):
        """Load the trained model and processor"""
        try:
            print(f"🔄 Loading model from {self.model_path}")
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_path)
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def predict_audio_file(self, audio_path):
        """
        Predict a single audio file and return probabilities
        
        Args:
            audio_path (str): Path to audio file
            
        Returns:
            dict: Prediction results with probabilities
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
            inputs = self.processor(
                waveform.squeeze().numpy(), 
                sampling_rate=16000, 
                return_tensors="pt", 
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1).item()
                confidence = probabilities[0][predicted_class].item()
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'probabilities': probabilities[0].cpu().numpy(),
                'raw_logits': outputs.logits[0].cpu().numpy()
            }
            
        except Exception as e:
            print(f"❌ Error processing {audio_path}: {e}")
            return None
    
    def generate_predictions_from_labels(self, label_file_path, limit=500):
        """
        Generate predictions for a subset of labeled data
        
        Args:
            label_file_path (str): Path to CSV label file
            limit (int): Maximum number of samples to test
            
        Returns:
            tuple: (true_labels, predicted_labels, probabilities, confidences)
        """
        print(f"📊 Generating predictions from {label_file_path}")
        
        # Load labels
        df = pd.read_csv(label_file_path)
        
        # Sample data to avoid long processing time
        if len(df) > limit:
            df = df.sample(n=limit, random_state=42)
            print(f"   Sampled {limit} files for analysis")
        
        true_labels = []
        predicted_labels = []
        probabilities = []
        confidences = []
        successful_predictions = 0
        
        print(f"   Processing {len(df)} audio files...")
        
        for idx, row in df.iterrows():
            # Convert condition to binary label
            true_label = 1 if row['condition'] == 'with_dysarthria' else 0
            
            # Get audio file path
            audio_path = row['filepath']
            
            # Check if file exists
            if not os.path.exists(audio_path):
                continue
                
            # Make prediction
            result = self.predict_audio_file(audio_path)
            
            if result is not None:
                true_labels.append(true_label)
                predicted_labels.append(result['predicted_class'])
                probabilities.append(result['probabilities'])
                confidences.append(result['confidence'])
                successful_predictions += 1
                
                # Progress update
                if successful_predictions % 50 == 0:
                    print(f"   Processed {successful_predictions} files...")
        
        print(f"✅ Successfully processed {successful_predictions} files")
        
        return (np.array(true_labels), 
                np.array(predicted_labels), 
                np.array(probabilities),
                np.array(confidences))
    
    def create_confusion_matrix_plot(self, true_labels, predicted_labels, save_path="confusion_matrix.png"):
        """
        Create a detailed confusion matrix visualization
        
        Args:
            true_labels (array): True labels
            predicted_labels (array): Predicted labels
            save_path (str): Path to save the plot
        """
        # Calculate confusion matrix
        cm = confusion_matrix(true_labels, predicted_labels)
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw counts confusion matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Without Dysarthria', 'With Dysarthria'],
                   yticklabels=['Without Dysarthria', 'With Dysarthria'],
                   ax=axes[0])
        axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Predicted Label')
        axes[0].set_ylabel('True Label')
        
        # Normalized confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
                   xticklabels=['Without Dysarthria', 'With Dysarthria'],
                   yticklabels=['Without Dysarthria', 'With Dysarthria'],
                   ax=axes[1])
        axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Predicted Label')
        axes[1].set_ylabel('True Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to {save_path}")
        
        # Print detailed metrics
        print("\n" + "="*60)
        print("📊 CONFUSION MATRIX ANALYSIS")
        print("="*60)
        
        tn, fp, fn, tp = cm.ravel()
        
        print(f"True Negatives (Correctly identified as healthy): {tn}")
        print(f"False Positives (Healthy labeled as dysarthric): {fp}")
        print(f"False Negatives (Dysarthric labeled as healthy): {fn}")
        print(f"True Positives (Correctly identified as dysarthric): {tp}")
        
        print(f"\n📈 Derived Metrics:")
        print(f"Sensitivity (Recall): {tp/(tp+fn):.3f}")
        print(f"Specificity: {tn/(tn+fp):.3f}")
        print(f"Precision: {tp/(tp+fp):.3f}")
        print(f"Accuracy: {(tp+tn)/(tp+tn+fp+fn):.3f}")
        
        return cm, fig
    
    def create_classification_report(self, true_labels, predicted_labels):
        """
        Generate detailed classification report
        
        Args:
            true_labels (array): True labels
            predicted_labels (array): Predicted labels
        """
        print("\n" + "="*60)
        print("📋 DETAILED CLASSIFICATION REPORT")
        print("="*60)
        
        # Generate classification report
        report = classification_report(
            true_labels, 
            predicted_labels,
            target_names=['Without Dysarthria', 'With Dysarthria'],
            digits=4
        )
        
        print(report)
        
        # Generate classification report as dict for further analysis
        report_dict = classification_report(
            true_labels, 
            predicted_labels,
            target_names=['Without Dysarthria', 'With Dysarthria'],
            output_dict=True
        )
        
        return report_dict
    
    def create_roc_curve(self, true_labels, probabilities, save_path="roc_curve.png"):
        """
        Create ROC curve analysis
        
        Args:
            true_labels (array): True labels
            probabilities (array): Prediction probabilities
            save_path (str): Path to save the plot
        """
        # Get probabilities for positive class (with dysarthria)
        pos_probs = probabilities[:, 1]
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(true_labels, pos_probs)
        roc_auc = auc(fpr, tpr)
        
        # Calculate Precision-Recall curve
        precision, recall, pr_thresholds = precision_recall_curve(true_labels, pos_probs)
        avg_precision = average_precision_score(true_labels, pos_probs)
        
        # Create plots
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # ROC Curve
        axes[0].plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
        axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0].set_xlim([0.0, 1.0])
        axes[0].set_ylim([0.0, 1.05])
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curve')
        axes[0].legend(loc="lower right")
        axes[0].grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        axes[1].plot(recall, precision, color='darkgreen', lw=2,
                    label=f'PR curve (AP = {avg_precision:.3f})')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision-Recall Curve')
        axes[1].legend(loc="lower left")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ ROC analysis saved to {save_path}")
        
        print(f"\n📈 ROC Analysis:")
        print(f"AUC-ROC: {roc_auc:.4f}")
        print(f"Average Precision: {avg_precision:.4f}")
        
        return roc_auc, avg_precision, fig
    
    def analyze_prediction_confidence(self, true_labels, predicted_labels, confidences, save_path="confidence_analysis.png"):
        """
        Analyze prediction confidence distribution
        
        Args:
            true_labels (array): True labels
            predicted_labels (array): Predicted labels  
            confidences (array): Prediction confidences
            save_path (str): Path to save the plot
        """
        # Create correct/incorrect prediction masks
        correct_mask = (true_labels == predicted_labels)
        incorrect_mask = ~correct_mask
        
        # Separate confidences
        correct_confidences = confidences[correct_mask]
        incorrect_confidences = confidences[incorrect_mask]
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Overall confidence distribution
        axes[0, 0].hist(confidences, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Overall Confidence Distribution')
        axes[0, 0].set_xlabel('Confidence')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(confidences.mean(), color='red', linestyle='--', 
                          label=f'Mean: {confidences.mean():.3f}')
        axes[0, 0].legend()
        
        # Correct vs Incorrect predictions
        axes[0, 1].hist([correct_confidences, incorrect_confidences], 
                       bins=20, alpha=0.7, 
                       label=['Correct', 'Incorrect'],
                       color=['green', 'red'])
        axes[0, 1].set_title('Confidence: Correct vs Incorrect Predictions')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # Confidence by true class
        class_0_confidences = confidences[true_labels == 0]
        class_1_confidences = confidences[true_labels == 1]
        
        axes[1, 0].hist([class_0_confidences, class_1_confidences],
                       bins=20, alpha=0.7,
                       label=['Without Dysarthria', 'With Dysarthria'],
                       color=['blue', 'orange'])
        axes[1, 0].set_title('Confidence by True Class')
        axes[1, 0].set_xlabel('Confidence')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        
        # Box plot comparison
        confidence_data = pd.DataFrame({
            'Confidence': confidences,
            'Prediction': ['Correct' if c else 'Incorrect' for c in correct_mask]
        })
        
        confidence_data.boxplot(column='Confidence', by='Prediction', ax=axes[1, 1])
        axes[1, 1].set_title('Confidence Distribution by Prediction Accuracy')
        axes[1, 1].set_xlabel('Prediction Accuracy')
        axes[1, 1].set_ylabel('Confidence')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confidence analysis saved to {save_path}")
        
        print(f"\n🎯 Confidence Analysis:")
        print(f"Mean confidence (correct): {correct_confidences.mean():.4f}")
        print(f"Mean confidence (incorrect): {incorrect_confidences.mean():.4f}")
        print(f"Overall mean confidence: {confidences.mean():.4f}")
        print(f"Predictions with >90% confidence: {(confidences > 0.9).mean()*100:.1f}%")
        
        return fig

def main():
    """Main function to run complete confusion matrix analysis"""
    
    print("🔍 DYSARTHRIA DETECTION - CONFUSION MATRIX ANALYSIS")
    print("="*70)
    
    # Initialize analyzer
    analyzer = ConfusionMatrixAnalyzer()
    
    # Load model
    if not analyzer.load_model():
        print("❌ Failed to load model. Make sure you have trained the model first.")
        return
    
    # Test with both datasets
    datasets = [
        ("labels/arraymic_labels.csv", "ArrayMic"),
        ("labels/headmic_labels.csv", "HeadMic")
    ]
    
    for label_path, dataset_name in datasets:
        if not os.path.exists(label_path):
            print(f"⚠️ {label_path} not found, skipping {dataset_name} analysis")
            continue
            
        print(f"\n🔬 Analyzing {dataset_name} dataset...")
        print("-" * 50)
        
        # Generate predictions
        true_labels, predicted_labels, probabilities, confidences = analyzer.generate_predictions_from_labels(
            label_path, limit=200  # Limit for faster analysis
        )
        
        if len(true_labels) == 0:
            print(f"❌ No valid predictions for {dataset_name}")
            continue
        
        # Create confusion matrix
        cm, cm_fig = analyzer.create_confusion_matrix_plot(
            true_labels, predicted_labels, 
            f"confusion_matrix_{dataset_name.lower()}.png"
        )
        
        # Classification report
        report = analyzer.create_classification_report(true_labels, predicted_labels)
        
        # ROC analysis
        roc_auc, avg_precision, roc_fig = analyzer.create_roc_curve(
            true_labels, probabilities,
            f"roc_analysis_{dataset_name.lower()}.png"
        )
        
        # Confidence analysis
        conf_fig = analyzer.analyze_prediction_confidence(
            true_labels, predicted_labels, confidences,
            f"confidence_analysis_{dataset_name.lower()}.png"
        )
        
        plt.close('all')  # Close figures to save memory
    
    print("\n" + "="*70)
    print("✅ CONFUSION MATRIX ANALYSIS COMPLETE!")
    print("="*70)
    print("📁 Generated files:")
    for dataset_name in ["arraymic", "headmic"]:
        print(f"   - confusion_matrix_{dataset_name}.png")
        print(f"   - roc_analysis_{dataset_name}.png") 
        print(f"   - confidence_analysis_{dataset_name}.png")

if __name__ == "__main__":
    main()