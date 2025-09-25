# Dysarthria Detection using Wav2Vec2

A state-of-the-art speech disorder detection system using transformer-based models to classify dysarthria vs. control speech patterns.

## 🎯 Overview

This project implements a robust dysarthria detection system using:
- **Wav2Vec2** transformer model for speech classification
- **TORGO dataset** with both ArrayMic and HeadMic recordings
- **Advanced preprocessing** with balanced sampling and class weighting
- **Comprehensive evaluation** with multiple metrics

## 📊 Model Performance

- **Architecture**: Wav2Vec2 for Sequence Classification
- **Training Data**: 17,000+ audio samples from TORGO dataset
- **Expected Accuracy**: >80% on balanced test set
- **Metrics**: Accuracy, F1-score, Precision, Recall

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd Speech-Disorder-Detection

# Install dependencies using uv (recommended)
uv sync

# Or using traditional pip
pip install -r requirements.txt
```

### 2. Prepare Data

Ensure your data structure looks like this:
```
Speech-Disorder-Detection/
├── labels/
│   ├── arraymic_labels.csv
│   └── headmic_labels.csv
├── torgo-dataset/
│   ├── F_Con/
│   ├── F_Dys/
│   ├── M_Con/
│   └── M_Dys/
└── ...
```

### 3. Train the Model

```bash
# Train with full pipeline
python dysarthria_detection_model.py
```

This will:
- Load and combine both ArrayMic and HeadMic datasets
- Create balanced training/evaluation splits
- Process audio files (16kHz, mono)
- Train Wav2Vec2 model for 10 epochs
- Save the trained model to `./wav2vec2-dysarthria-final/`

### 4. Make Predictions

```python
from dysarthria_detection_model import DysarthriaDetectionModel

# Initialize the detector
detector = DysarthriaDetectionModel()

# Make prediction on new audio file
result = detector.predict('path/to/audio/file.wav')

print(f"Prediction: {result['label']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📁 File Structure

```
Speech-Disorder-Detection/
├── dysarthria_detection_model.py  # Main model implementation
├── usage_example.py               # Usage examples
├── requirements.txt               # Python dependencies
├── detection.ipynb               # Jupyter notebook version
├── labels/                       # Dataset labels
│   ├── arraymic_labels.csv
│   └── headmic_labels.csv
└── torgo-dataset/               # Audio files
    ├── F_Con/
    ├── F_Dys/
    ├── M_Con/
    └── M_Dys/
```

## 🔧 Configuration

### Training Parameters

You can modify these parameters in the `train_model()` method:

```python
training_args = TrainingArguments(
    num_train_epochs=10,           # Number of training epochs
    per_device_train_batch_size=8, # Batch size (adjust for your GPU)
    learning_rate=3e-5,            # Learning rate
    warmup_steps=200,              # Warmup steps
    # ... other parameters
)
```

### Dataset Configuration

Modify dataset size in `create_balanced_dataset()`:

```python
# Use up to 4000 samples per class (8000 total)
max_samples_per_class = 4000
```

## 📈 Key Features

### 1. **Advanced Audio Preprocessing**
- Automatic resampling to 16kHz
- Mono conversion for stereo files
- Variable-length sequence handling
- Error-resistant audio loading

### 2. **Balanced Training**
- Combines ArrayMic and HeadMic datasets
- Stratified sampling for class balance
- Class weight computation for imbalanced data

### 3. **Optimized Training**
- Gradient accumulation for effective larger batch sizes
- Learning rate warmup
- Early stopping on best F1 score
- Model checkpointing

### 4. **Comprehensive Evaluation**
- Accuracy, F1-score, Precision, Recall
- Per-class performance analysis
- Confidence scores for predictions

## 🎛️ Advanced Usage

### Custom Model Training

```python
# Initialize with custom model
detector = DysarthriaDetectionModel("facebook/wav2vec2-large")

# Load custom dataset
df_combined = detector.load_and_combine_datasets(
    arraymic_path="path/to/arraymic.csv",
    headmic_path="path/to/headmic.csv"
)

# Create larger dataset
train_dataset, eval_dataset = detector.create_balanced_dataset(
    df_combined, 
    max_samples_per_class=5000  # Use more data
)
```

### Batch Prediction

```python
import os

# Predict on multiple files
audio_files = ['file1.wav', 'file2.wav', 'file3.wav']
results = []

for audio_file in audio_files:
    if os.path.exists(audio_file):
        result = detector.predict(audio_file)
        results.append({
            'file': audio_file,
            'prediction': result['label'],
            'confidence': result['confidence']
        })

# Display results
for result in results:
    print(f"{result['file']}: {result['prediction']} ({result['confidence']:.2%})")
```

## 🔍 Model Architecture

```
Input Audio (WAV) → Wav2Vec2Processor → Wav2Vec2ForSequenceClassification
                                                     ↓
                                            [Control, Dysarthria]
                                                     ↓
                                              Softmax → Prediction
```

**Model Details:**
- Base Model: `facebook/wav2vec2-base` (94M parameters)
- Classification Head: 2 classes (Control vs Dysarthria)
- Input: Variable-length audio (up to 10 seconds)
- Output: Class probabilities + confidence scores

## 📊 Performance Improvements

This implementation includes several optimizations over basic approaches:

1. **Data Quality**: Combines both microphone types for robustness
2. **Class Balance**: Addresses dataset imbalance issues
3. **Training Efficiency**: Optimized hyperparameters and batch processing
4. **Evaluation**: Comprehensive metrics beyond simple accuracy

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Reduce batch size
   per_device_train_batch_size=4  # Instead of 8
   ```

2. **Audio Loading Errors**
   ```python
   # Check audio file format and path
   # Supported: WAV, MP3, FLAC
   ```

3. **Dataset Not Found**
   ```bash
   # Ensure correct paths in CSV files
   # Use relative paths: ./torgo-dataset/...
   ```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{dysarthria_detection_2025,
  title={Dysarthria Detection using Wav2Vec2},
  author={Speech Disorder Detection Project},
  year={2025},
  url={https://github.com/your-repo}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📞 Support

For questions and support:
- Open an issue on GitHub
- Check the documentation in the code files
- Review the Jupyter notebook for step-by-step examples

---

**Made with 🧠 by the Speech Disorder Detection Team**
