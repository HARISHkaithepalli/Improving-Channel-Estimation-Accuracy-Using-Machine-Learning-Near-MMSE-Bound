"""
train.py - Main training script for channel estimation model
Usage: python train-script.py --config src/config/config.yaml
"""
import os
import sys
import argparse
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.config.config import Config, load_config
    from src.model.model import ChannelEstimationModel
    from src.train.train import train_model
except ModuleNotFoundError as e:
    print(f"Error: {e}")
    print(f"Current PYTHONPATH: {os.environ.get('PYTHONPATH', '')}")
    print(f"Project root added to path: {PROJECT_ROOT}")
    print("Please ensure the following directory structure exists:")
    print("""
    Yukta/
    ├── src/
    │   ├── __init__.py
    │   ├── config/
    │   │   ├── __init__.py
    │   │   └── config.py
    │   ├── model/
    │   │   ├── __init__.py
    │   │   └── model.py
    │   └── train/
    │       ├── __init__.py
    │       └── train.py
    ├── scripts/
    └── train-script.py
    """)
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Train channel estimation model')
    parser.add_argument('--config', type=str, required=True,
                      help='Path to configuration file (e.g., src/config/config.yaml)')
    
    args = parser.parse_args()
    
    # Resolve config path relative to project root
    config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
        
    print(f"Loading config from: {config_path}")
    config = load_config(str(config_path))
    
    model = ChannelEstimationModel(config)
    train_model(model, config)

if __name__ == "__main__":
    main()