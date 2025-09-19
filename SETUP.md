# 🚀 Setup Guide

## Quick Start

### 1. Environment Setup
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Test Installation
```bash
# Test basic imports
python3 -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
python3 -c "import streamlit as st; print('Streamlit installed successfully')"
```

### 3. Run Quick Demo
```bash
# Option 1: Interactive demo
python3 run_demo.py

# Option 2: Web interface
streamlit run streamlit_app.py
```

## Troubleshooting

### Common Issues

**TensorFlow Installation Issues**
```bash
# For Apple Silicon Macs
pip install tensorflow-macos tensorflow-metal

# For CUDA GPUs
pip install tensorflow[and-cuda]

# CPU only (universal)
pip install tensorflow-cpu
```

**Memory Issues**
- Reduce batch size in configuration
- Use mixed precision training
- Close other applications

**Import Errors**
```bash
# Reinstall dependencies
pip uninstall tensorflow
pip install tensorflow>=2.15.0
```

## Project Structure
```
├── transfer_learning_advanced.py  # Main pipeline
├── data_generator.py             # Mock data generation
├── streamlit_app.py              # Web interface
├── run_demo.py                   # Quick demo
├── requirements.txt              # Dependencies
└── README.md                     # Documentation
```

## Usage Examples

### Basic Usage
```python
from transfer_learning_advanced import AdvancedTransferLearning

# Initialize
tl = AdvancedTransferLearning(
    model_name='efficientnetv2-b0',
    num_classes=2
)

# Build model
model = tl.build_model()
```

### Generate Dataset
```python
from data_generator import create_balanced_dataset

dataset_info = create_balanced_dataset(
    output_dir="my_dataset",
    samples_per_class=500
)
```

### Web Interface
```bash
streamlit run streamlit_app.py
# Open http://localhost:8501
```
