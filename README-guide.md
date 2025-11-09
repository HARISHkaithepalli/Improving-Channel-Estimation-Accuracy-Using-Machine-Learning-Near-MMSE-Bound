# ML Channel Estimation with Near MMSE Performance

A comprehensive machine learning framework for improving channel estimation accuracy in MIMO systems, approaching the Minimum Mean Square Error (MMSE) theoretical bound.

## Project Overview

This project implements state-of-the-art machine learning models (DNNs, CNNs, RNNs, Transformers) for channel estimation in 5G/6G wireless systems. The goal is to exceed traditional Least Squares (LS) and match or exceed MMSE performance while maintaining computational efficiency.

## Key Features

- **Multiple Model Architectures**: DNN, CNN, RNN, Transformer, and Residual Networks
- **MMSE Performance Tracking**: Continuous benchmarking against theoretical MMSE bounds
- **Comprehensive Metrics**: NMSE, BER, SNR analysis
- **Real Dataset Support**: COST 2100 and CDL channel models
- **Training Pipeline**: Complete training, validation, and testing infrastructure
- **Visualization Tools**: Comprehensive plotting and analysis utilities

## Directory Structure

```
ML_CHANNEL_ESTIMATION/
├── data/              # Dataset storage (raw, processed, splits)
├── src/               # Source code modules
│   ├── config/        # Configuration management
│   ├── data/          # Data loading and preprocessing
│   ├── models/        # Model architectures
│   ├── losses/        # Custom loss functions
│   ├── metrics/       # Evaluation metrics
│   ├── training/      # Training logic
│   ├── inference/     # Inference pipeline
│   ├── visualization/ # Plotting utilities
│   └── utils/         # General utilities
├── notebooks/         # Jupyter notebooks for exploration
├── scripts/           # Executable scripts
├── tests/             # Unit tests
├── models/            # Trained model checkpoints
├── results/           # Results and visualizations
└── docs/              # Documentation
```

## Installation

```bash
# Clone repository
git clone <repository_url>
cd ML_CHANNEL_ESTIMATION

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install project in development mode
pip install -e .
```

## Quick Start

```bash
# 1. Prepare data
python scripts/generate_data.py
python scripts/preprocess_data.py
python scripts/split_dataset.py

# 2. Train model
python scripts/train.py --config config.yaml

# 3. Evaluate
python scripts/evaluate.py --model-path models/best_models/best_model.pt

# 4. Generate results
python scripts/plot_results.py
```

## Configuration

Edit `src/config/hyperparameters.yaml` to customize:
- Model architecture parameters
- Training hyperparameters (learning rate, batch size, epochs)
- Dataset parameters
- SNR ranges and scenarios

## Requirements

- Python 3.8+
- PyTorch or TensorFlow
- NumPy, SciPy
- Matplotlib, Seaborn
- Scikit-learn
- NVIDIA GPU recommended

## Citation

If you use this project, please cite:

```bibtex
@project{ml_channel_estimation_2025,
  title={Improving Channel Estimation Accuracy with Machine Learning Near MMSE Bound},
  year={2025}
}
```

## License

MIT License - See LICENSE file for details

## Contact

For questions or issues, please open an issue on the repository.