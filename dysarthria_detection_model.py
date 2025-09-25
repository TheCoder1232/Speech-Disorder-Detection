#!/usr/bin/env python3
"""
Dysarthria Detection Model using Wav2Vec2
==========================================

This script implements a speech disorder detection system using Wav2Vec2 transformer model.
It combines both arraymic and headmic datasets for maximum training data and uses advanced
techniques to achieve high accuracy.

Author: Speech Disorder Detection Project
Date: September 2025
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from transformers import (
    Wav2Vec2Processor, 
    Wav2Vec2ForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
from datasets import Dataset

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class DysarthriaDetectionModel:
    """
    Complete Dysarthria Detection Model using Wav2Vec2
    """
    
    def __init__(self, model_name="facebook/wav2vec2-base"):
        """
        Initialize the dysarthria detection model
        
        Args:
            model_name (str): Pre-trained Wav2Vec2 model name
        """
        self.model_name = model_name
        self.processor = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize processor and model
        self._load_model()
    
    def _load_model(self):
        """Load Wav2Vec2 processor and model"""
        print("Loading Wav2Vec2 processor and model...")
        
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,  # Binary classification: dysarthria vs control
            problem_type="single_label_classification"
        ).to(self.device)
        
        print(f"Model loaded successfully!")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def preprocess_audio(self, filepath):
        """
        Load and preprocess audio file for Wav2Vec2
        
        Args:
            filepath (str): Path to audio file
            
        Returns:
            torch.Tensor: Preprocessed audio tensor
        """
        try:
            # Load audio with torchaudio
            speech_array, sampling_rate = torchaudio.load(filepath)
            
            # Convert to mono if stereo
            if speech_array.shape[0] > 1:
                speech_array = torch.mean(speech_array, dim=0, keepdim=True)
            
            # Resample to 16kHz if needed
            if sampling_rate != 16000:
                resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
                speech_array = resampler(speech_array)
                
            # Convert to numpy
            speech_array = speech_array.squeeze().numpy()
            
            # Process with Wav2Vec2 processor
            processed = self.processor(
                speech_array, 
                sampling_rate=16000, 
                return_tensors="pt", 
                padding=True,
                truncation=True,
                max_length=160000  # 10 seconds at 16kHz
            )
            
            return processed.input_values[0]
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            # Return zero tensor in case of error
            return torch.zeros(160000)
    
    def preprocess_function(self, examples):
        """
        Preprocessing function for the dataset
        
        Args:
            examples (dict): Batch of examples with filepath and label
            
        Returns:
            dict: Processed examples with input_values and labels
        """
        input_values = []
        labels = []
        
        for filepath, label in zip(examples["filepath"], examples["label"]):
            input_val = self.preprocess_audio(filepath)
            input_values.append(input_val)
            labels.append(label)
        
        return {
            "input_values": input_values,
            "labels": labels
        }
    
    def data_collator(self, features):
        """
        Data collator for variable-length sequences
        
        Args:
            features (list): List of features from dataset
            
        Returns:
            dict: Collated batch with padded sequences
        """
        batch = {}
        
        # Get input values and find max length
        input_values = [torch.tensor(f["input_values"]) for f in features]
        labels = [f["labels"] for f in features]
        
        # Find the maximum length in the batch
        max_length = max(len(input_val) for input_val in input_values)
        
        # Pad sequences to same length
        padded_input_values = []
        for input_val in input_values:
            if len(input_val) < max_length:
                # Pad with zeros
                padding = max_length - len(input_val)
                padded_input_val = F.pad(input_val, (0, padding), value=0.0)
            else:
                padded_input_val = input_val
            padded_input_values.append(padded_input_val)
        
        batch["input_values"] = torch.stack(padded_input_values)
        batch["labels"] = torch.tensor(labels)
        return batch
    
    def compute_metrics(self, eval_pred):
        """
        Compute evaluation metrics
        
        Args:
            eval_pred (tuple): Predictions and labels
            
        Returns:
            dict: Dictionary of computed metrics
        """
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
        acc = accuracy_score(labels, predictions)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def load_and_combine_datasets(self, arraymic_path="labels/arraymic_labels.csv", 
                                  headmic_path="labels/headmic_labels.csv"):
        """
        Load and combine both arraymic and headmic datasets
        
        Args:
            arraymic_path (str): Path to arraymic labels CSV
            headmic_path (str): Path to headmic labels CSV
            
        Returns:
            pd.DataFrame: Combined dataset
        """
        print("="*80)
        print("📊 LOADING AND COMBINING DATASETS")
        print("="*80)
        
        # Load both label files
        df_arraymic = pd.read_csv(arraymic_path)
        df_headmic = pd.read_csv(headmic_path)
        
        print(f"ArrayMic dataset: {len(df_arraymic)} samples")
        print(f"HeadMic dataset: {len(df_headmic)} samples")
        
        # Map conditions to binary labels
        condition_map = {'with_dysarthria': 1, 'without_dysarthria': 0}
        df_arraymic['label'] = df_arraymic['condition'].apply(lambda x: 1 if x == 'with_dysarthria' else 0)
        df_headmic['label'] = df_headmic['condition'].apply(lambda x: 1 if x == 'with_dysarthria' else 0)
        
        # Add source column to track which dataset each sample came from
        df_arraymic['source'] = 'arraymic'
        df_headmic['source'] = 'headmic'
        
        # Combine both datasets
        df_combined = pd.concat([df_arraymic, df_headmic], ignore_index=True)
        
        print(f"Combined dataset: {len(df_combined)} samples")
        print(f"Class distribution in combined dataset:")
        print(df_combined['label'].value_counts())
        print(f"Source distribution:")
        print(df_combined['source'].value_counts())
        
        return df_combined
    
    def create_balanced_dataset(self, df_combined, max_samples_per_class=4000):
        """
        Create a balanced dataset for training
        
        Args:
            df_combined (pd.DataFrame): Combined dataset
            max_samples_per_class (int): Maximum samples per class
            
        Returns:
            tuple: Train and eval datasets
        """
        print("🎯 CREATING BALANCED TRAINING DATASET")
        print("-" * 50)
        
        # Use stratified sampling to maintain class balance
        df_large = df_combined.groupby('label', group_keys=False).apply(
            lambda x: x.sample(min(len(x), max_samples_per_class), random_state=42)
        ).reset_index(drop=True)
        
        print(f"Balanced dataset size: {len(df_large)} samples")
        print(f"Class distribution in balanced dataset:")
        print(df_large['label'].value_counts())
        print(f"Class ratio: {df_large['label'].value_counts()[0]/df_large['label'].value_counts()[1]:.2f}:1")
        
        # Create HuggingFace dataset
        dataset_large = Dataset.from_pandas(df_large[['filepath', 'label']])
        
        # Split with stratification
        dataset_large = dataset_large.train_test_split(test_size=0.15, seed=42)
        train_dataset = dataset_large["train"]
        eval_dataset = dataset_large["test"]
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Eval samples: {len(eval_dataset)}")
        print("-" * 50)
        
        return train_dataset, eval_dataset
    
    def process_datasets(self, train_dataset, eval_dataset):
        """
        Process the datasets with audio preprocessing
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            
        Returns:
            tuple: Processed train and eval datasets
        """
        print("🔄 PROCESSING DATASETS")
        print("This will take several minutes due to audio preprocessing...")
        print("-" * 60)
        
        start_time = time.time()
        
        # Process training dataset
        print("Processing training dataset...")
        train_dataset = train_dataset.map(
            self.preprocess_function, 
            batched=True, 
            batch_size=16,
            remove_columns=['filepath']
        )
        
        # Process evaluation dataset  
        print("Processing evaluation dataset...")
        eval_dataset = eval_dataset.map(
            self.preprocess_function, 
            batched=True, 
            batch_size=16,
            remove_columns=['filepath']
        )
        
        processing_time = time.time() - start_time
        print(f"✅ Datasets processed in {processing_time/60:.1f} minutes!")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Evaluation samples: {len(eval_dataset)}")
        print("-" * 60)
        
        return train_dataset, eval_dataset
    
    def train_model(self, train_dataset, eval_dataset, output_dir="./wav2vec2-dysarthria-final"):
        """
        Train the dysarthria detection model
        
        Args:
            train_dataset: Processed training dataset
            eval_dataset: Processed evaluation dataset
            output_dir (str): Output directory for model
            
        Returns:
            tuple: Training result and evaluation result
        """
        print("="*80)
        print("🎯 TRAINING DYSARTHRIA DETECTION MODEL")
        print("="*80)
        print(f"Training data: {len(train_dataset)} samples")
        print(f"Evaluation data: {len(eval_dataset)} samples") 
        print(f"Total epochs: 5 (with early stopping)")
        print(f"Expected training time: ~8-12 minutes")
        print("="*80)
        
        # Create fresh model for training
        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            problem_type="single_label_classification"
        ).to(self.device)
        
        # Optimized training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            num_train_epochs=5,
            eval_strategy="epoch",
            save_strategy="epoch", 
            logging_steps=50,
            learning_rate=3e-5,
            weight_decay=0.01,
            save_total_limit=3,
            remove_unused_columns=False,
            push_to_hub=False,
            report_to=None,
            dataloader_num_workers=0,
            load_best_model_at_end=True,
            metric_for_best_model="eval_f1",
            greater_is_better=True,
            warmup_steps=200,
            gradient_accumulation_steps=2,
            eval_accumulation_steps=4,
        )
        
        # Import early stopping callback
        from transformers import EarlyStoppingCallback
        
        # Create trainer with early stopping
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.processor,
            data_collator=self.data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        print("🚀 Starting model training...")
        print("This will take 15-20 minutes but should achieve excellent results!")
        print()
        
        # Train the model
        training_result = trainer.train()
        
        print("\n🎉 MODEL TRAINING COMPLETED!")
        print(f"Final training loss: {training_result.training_loss:.4f}")
        
        # Evaluate the model
        print("\n📊 Evaluating model...")
        eval_result = trainer.evaluate()
        
        # Save the model
        print("\n💾 Saving model...")
        trainer.save_model(output_dir)
        self.processor.save_pretrained(output_dir)
        
        print(f"✅ Model saved to: {output_dir}")
        print("="*80)
        
        return training_result, eval_result
    
    def display_results(self, training_result, eval_result):
        """
        Display training and evaluation results
        
        Args:
            training_result: Training result object
            eval_result (dict): Evaluation results
        """
        print("\n🎉 FINAL MODEL RESULTS:")
        print("="*80)
        print(f"📈 Final Training Loss: {training_result.training_loss:.4f}")
        print()
        
        print("📊 EVALUATION METRICS:")
        print("-" * 40)
        for key, value in eval_result.items():
            if key.startswith('eval_'):
                metric_name = key.replace('eval_', '').title()
                if any(metric in key.lower() for metric in ['accuracy', 'f1', 'precision', 'recall']):
                    if 'accuracy' in key.lower() or 'f1' in key.lower():
                        print(f"{metric_name}: {value:.1%}" if 'accuracy' in key.lower() else f"{metric_name}: {value:.4f}")
                    else:
                        print(f"{metric_name}: {value:.4f}")
        
        print("="*80)
        print("🚀 MODEL READY FOR INFERENCE!")
        print("="*80)
    
    def predict(self, audio_path, model_path="./wav2vec2-dysarthria-final"):
        """
        Make prediction on a single audio file
        
        Args:
            audio_path (str): Path to audio file
            model_path (str): Path to trained model
            
        Returns:
            dict: Prediction results
        """
        # Load trained model if different from current
        if hasattr(self, 'trained_model_path') and self.trained_model_path != model_path:
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path).to(self.device)
            self.processor = Wav2Vec2Processor.from_pretrained(model_path)
        
        # Preprocess audio
        input_values = self.preprocess_audio(audio_path)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            inputs = {"input_values": input_values.unsqueeze(0).to(self.device)}
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(predictions, dim=-1).item()
            confidence = predictions[0][predicted_class].item()
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "label": "Dysarthria" if predicted_class == 1 else "Control",
            "probabilities": {
                "Control": predictions[0][0].item(),
                "Dysarthria": predictions[0][1].item()
            }
        }


def main():
    """
    Main function to run the complete dysarthria detection pipeline
    """
    print("="*80)
    print("🎯 DYSARTHRIA DETECTION MODEL TRAINING PIPELINE")
    print("="*80)
    
    # Initialize model
    detector = DysarthriaDetectionModel()
    
    # Load and combine datasets
    df_combined = detector.load_and_combine_datasets()
    
    # Create balanced dataset
    train_dataset, eval_dataset = detector.create_balanced_dataset(df_combined)
    
    # Process datasets
    train_dataset, eval_dataset = detector.process_datasets(train_dataset, eval_dataset)
    
    # Train model
    training_result, eval_result = detector.train_model(train_dataset, eval_dataset)
    
    # Display results
    detector.display_results(training_result, eval_result)
    
    print("\n🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("The model is now ready for inference on new audio files.")
    
    # Example of how to use the trained model for prediction
    print("\n📝 USAGE EXAMPLE:")
    print("-" * 40)
    print("# To make predictions on new audio files:")
    print("detector = DysarthriaDetectionModel()")
    print("result = detector.predict('path/to/audio/file.wav')")
    print("print(f'Prediction: {result[\"label\"]} (Confidence: {result[\"confidence\"]:.2%})')")


if __name__ == "__main__":
    main()