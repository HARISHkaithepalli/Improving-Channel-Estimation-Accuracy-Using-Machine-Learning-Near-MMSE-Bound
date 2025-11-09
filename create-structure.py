"""
create_project_structure.py - Automatically create project directory structure
Run this script once to set up the entire project structure
"""

import os
from pathlib import Path


def create_directory_structure():
    """Create the complete project directory structure"""
    
    base_dirs = [
        # Data directories
        'data/raw',
        'data/processed',
        'data/external',
        'data/splits/train',
        'data/splits/val',
        'data/splits/test',
        
        # Source code directories
        'src/config',
        'src/data',
        'src/models',
        'src/losses',
        'src/metrics',
        'src/training',
        'src/inference',
        'src/visualization',
        'src/utils',
        
        # Notebooks and scripts
        'notebooks',
        'scripts',
        'tests',
        
        # Models and results
        'models/saved_models',
        'models/best_models',
        'models/baseline_models',
        
        'results/training_logs',
        'results/evaluation_results',
        'results/figures/nmse_plots',
        'results/figures/ber_plots',
        'results/figures/snr_analysis',
        'results/figures/training_curves',
        'results/figures/comparison_plots',
        'results/reports',
        
        # Documentation
        'docs',
    ]
    
    # Create all directories
    for directory in base_dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    # Create __init__.py files for Python packages
    init_files = [
        'src/__init__.py',
        'src/config/__init__.py',
        'src/data/__init__.py',
        'src/models/__init__.py',
        'src/losses/__init__.py',
        'src/metrics/__init__.py',
        'src/training/__init__.py',
        'src/inference/__init__.py',
        'src/visualization/__init__.py',
        'src/utils/__init__.py',
        'tests/__init__.py',
    ]
    
    for init_file in init_files:
        Path(init_file).touch(exist_ok=True)
        print(f"✓ Created: {init_file}")
    
    # Create README files in key directories
    readme_files = {
        'data/raw/README.md': '# Raw Data\n\nStore raw channel estimation datasets here.',
        'data/processed/README.md': '# Processed Data\n\nStore preprocessed and normalized datasets here.',
        'notebooks/README.md': '# Notebooks\n\nJupyter notebooks for data exploration and analysis.',
        'scripts/README.md': '# Scripts\n\nExecutable Python scripts for training, evaluation, and inference.',
        'tests/README.md': '# Tests\n\nUnit tests for project modules.',
        'docs/README.md': '# Documentation\n\nProject documentation and API reference.',
    }
    
    for readme_path, content in readme_files.items():
        with open(readme_path, 'w') as f:
            f.write(content)
        print(f"✓ Created: {readme_path}")
    
    # Create .gitkeep files for empty directories
    gitkeep_dirs = [
        'data/raw',
        'data/external',
        'models/baseline_models',
        'results/reports',
    ]
    
    for directory in gitkeep_dirs:
        gitkeep_path = os.path.join(directory, '.gitkeep')
        Path(gitkeep_path).touch(exist_ok=True)
        print(f"✓ Created: {gitkeep_path}")
    
    print("\n✓ Project structure created successfully!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Download/generate datasets and place in data/raw/")
    print("3. Update src/config/config.yaml with your settings")
    print("4. Run training: python scripts/train.py --config src/config/config.yaml")


if __name__ == '__main__':
    create_directory_structure()