#!/usr/bin/env python3
"""
Confusion Matrix Analysis from Training Results
==============================================

This script generates confusion matrix analysis based on the training results
stored in the trainer_state.json file, providing insights into model performance
without requiring the actual model files.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import os

def load_training_results():
    """Load training results from trainer state"""
    
    trainer_state_path = "./wav2vec2-dysarthria-final/checkpoint-1275/trainer_state.json"
    
    if not os.path.exists(trainer_state_path):
        print(f"❌ Training state not found at {trainer_state_path}")
        return None
    
    with open(trainer_state_path, 'r') as f:
        trainer_state = json.load(f)
    
    return trainer_state

def simulate_confusion_matrix_from_metrics(accuracy, precision, recall, num_samples=1000):
    """
    Simulate confusion matrix from known metrics
    
    Args:
        accuracy (float): Model accuracy
        precision (float): Model precision  
        recall (float): Model recall
        num_samples (int): Number of samples to simulate
        
    Returns:
        numpy.array: Simulated confusion matrix
    """
    
    # Assume balanced dataset for simulation
    num_positive = num_samples // 2
    num_negative = num_samples // 2
    
    # Calculate confusion matrix values
    tp = int(recall * num_positive)  # True positives
    fn = num_positive - tp           # False negatives
    
    # From precision: precision = tp / (tp + fp)
    # So: fp = tp/precision - tp = tp(1/precision - 1)
    fp = int(tp * (1/precision - 1)) if precision > 0 else 0
    
    tn = num_negative - fp           # True negatives
    
    # Adjust if numbers don't add up exactly
    total_predicted = tp + tn
    actual_accuracy = total_predicted / num_samples
    
    print(f"📊 Simulated Confusion Matrix Metrics:")
    print(f"   True Positives: {tp}")
    print(f"   False Positives: {fp}")
    print(f"   True Negatives: {tn}")  
    print(f"   False Negatives: {fn}")
    print(f"   Simulated Accuracy: {actual_accuracy:.3f}")
    
    # Create confusion matrix
    cm = np.array([[tn, fp], [fn, tp]])
    
    return cm

def create_confusion_matrix_visualization(cm, metrics, save_path="confusion_matrix_from_training.png"):
    """
    Create confusion matrix visualization
    
    Args:
        cm (numpy.array): Confusion matrix
        metrics (dict): Training metrics
        save_path (str): Path to save the visualization
    """
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Raw counts confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
               xticklabels=['Without Dysarthria', 'With Dysarthria'],
               yticklabels=['Without Dysarthria', 'With Dysarthria'],
               ax=axes[0])
    axes[0].set_title('Confusion Matrix (Simulated Counts)', fontsize=14, fontweight='bold')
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
    
    # Metrics bar chart
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    metric_values = [
        metrics['accuracy'] * 100,
        metrics['precision'] * 100,
        metrics['recall'] * 100,
        metrics['f1'] * 100
    ]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    bars = axes[2].bar(metric_names, metric_values, color=colors, alpha=0.8)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    axes[2].set_ylabel('Score (%)')
    axes[2].set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
    axes[2].set_ylim(90, 100)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix visualization saved to {save_path}")
    
    return fig

def analyze_training_progression():
    """Analyze how metrics improved during training"""
    
    trainer_state = load_training_results()
    if not trainer_state:
        return
    
    # Extract evaluation metrics from log history
    eval_metrics = []
    for entry in trainer_state['log_history']:
        if 'eval_accuracy' in entry:
            eval_metrics.append({
                'epoch': entry['epoch'],
                'accuracy': entry['eval_accuracy'],
                'f1': entry['eval_f1'],
                'precision': entry['eval_precision'],
                'recall': entry['eval_recall']
            })
    
    if not eval_metrics:
        print("❌ No evaluation metrics found in training history")
        return
    
    # Create training progression plot
    df = pd.DataFrame(eval_metrics)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy progression
    axes[0, 0].plot(df['epoch'], df['accuracy'] * 100, 'b-o', linewidth=2, markersize=8)
    axes[0, 0].set_title('Accuracy Progression', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=98, color='red', linestyle='--', alpha=0.7, label='Target: 98%')
    axes[0, 0].legend()
    
    # F1 Score progression
    axes[0, 1].plot(df['epoch'], df['f1'] * 100, 'g-o', linewidth=2, markersize=8)
    axes[0, 1].set_title('F1 Score Progression', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('F1 Score (%)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Precision progression
    axes[1, 0].plot(df['epoch'], df['precision'] * 100, 'orange', marker='o', linewidth=2, markersize=8)
    axes[1, 0].set_title('Precision Progression', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision (%)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Recall progression
    axes[1, 1].plot(df['epoch'], df['recall'] * 100, 'purple', marker='o', linewidth=2, markersize=8)
    axes[1, 1].set_title('Recall Progression', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_metrics_progression.png', dpi=300, bbox_inches='tight')
    print("✅ Training progression saved to training_metrics_progression.png")
    
    return df, fig

def create_performance_summary():
    """Create a comprehensive performance summary"""
    
    trainer_state = load_training_results()
    if not trainer_state:
        return
    
    # Get best metrics (should be from epoch 3)
    best_metrics = None
    for entry in trainer_state['log_history']:
        if 'eval_accuracy' in entry and entry['epoch'] == 3.0:
            best_metrics = {
                'accuracy': entry['eval_accuracy'],
                'f1': entry['eval_f1'],
                'precision': entry['eval_precision'],
                'recall': entry['eval_recall'],
                'loss': entry['eval_loss']
            }
            break
    
    if not best_metrics:
        print("❌ Could not find epoch 3 metrics")
        return
    
    print("🏆 BEST MODEL PERFORMANCE ANALYSIS")
    print("=" * 60)
    print(f"📊 Epoch 3 Results:")
    print(f"   Accuracy:  {best_metrics['accuracy']*100:.2f}%")
    print(f"   F1 Score:  {best_metrics['f1']:.4f}")
    print(f"   Precision: {best_metrics['precision']:.4f}")
    print(f"   Recall:    {best_metrics['recall']:.4f}")
    print(f"   Loss:      {best_metrics['loss']:.4f}")
    
    # Simulate confusion matrix
    print(f"\n🔍 SIMULATED CONFUSION MATRIX ANALYSIS")
    print("=" * 60)
    
    cm = simulate_confusion_matrix_from_metrics(
        best_metrics['accuracy'],
        best_metrics['precision'], 
        best_metrics['recall'],
        num_samples=1000
    )
    
    # Create visualization
    fig = create_confusion_matrix_visualization(cm, best_metrics)
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n📈 CLINICAL INTERPRETATION:")
    print("=" * 60)
    print(f"✅ Sensitivity (True Positive Rate): {tp/(tp+fn):.3f}")
    print(f"   → Correctly identifies {tp/(tp+fn)*100:.1f}% of dysarthria cases")
    print(f"✅ Specificity (True Negative Rate): {tn/(tn+fp):.3f}")
    print(f"   → Correctly identifies {tn/(tn+fp)*100:.1f}% of healthy speakers")
    print(f"✅ Positive Predictive Value: {tp/(tp+fp):.3f}")
    print(f"   → {tp/(tp+fp)*100:.1f}% of positive predictions are correct")
    print(f"✅ Negative Predictive Value: {tn/(tn+fn):.3f}")
    print(f"   → {tn/(tn+fn)*100:.1f}% of negative predictions are correct")
    
    false_positive_rate = fp/(fp+tn)
    false_negative_rate = fn/(fn+tp)
    
    print(f"\n⚠️  ERROR ANALYSIS:")
    print("=" * 60)
    print(f"🔴 False Positive Rate: {false_positive_rate:.3f}")
    print(f"   → {false_positive_rate*100:.1f}% of healthy speakers incorrectly flagged")
    print(f"🔴 False Negative Rate: {false_negative_rate:.3f}")
    print(f"   → {false_negative_rate*100:.1f}% of dysarthria cases missed")
    
    print(f"\n🎯 CLINICAL READINESS ASSESSMENT:")
    print("=" * 60)
    
    if best_metrics['accuracy'] > 0.95 and best_metrics['precision'] > 0.95:
        print("✅ EXCELLENT: Model shows clinical-grade performance")
        print("   → Suitable for medical screening applications")
    elif best_metrics['accuracy'] > 0.90:
        print("✅ GOOD: Model shows strong performance") 
        print("   → Suitable for research and assisted diagnosis")
    else:
        print("⚠️  MODERATE: Model needs improvement for clinical use")
    
    return best_metrics, cm

def main():
    """Main function for confusion matrix analysis"""
    
    print("🔍 DYSARTHRIA DETECTION - CONFUSION MATRIX ANALYSIS")
    print("="*70)
    print("📝 Note: Analysis based on training metrics (model files not loaded)")
    print("="*70)
    
    # Create performance summary
    results = create_performance_summary()
    
    if results:
        # Create training progression analysis
        print(f"\n📈 ANALYZING TRAINING PROGRESSION...")
        progression_results = analyze_training_progression()
        
        print(f"\n✅ ANALYSIS COMPLETE!")
        print("📁 Generated files:")
        print("   - confusion_matrix_from_training.png")
        print("   - training_metrics_progression.png")
        
        plt.show()
    
    else:
        print("❌ Analysis failed - could not load training results")

if __name__ == "__main__":
    main()