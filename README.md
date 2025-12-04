# Hidden Trigger Backdoor Attack Implementation

This is a PyTorch implementation of the paper "Hidden Trigger Backdoor Attacks" (Saha et al.) with a clean, modular structure.

## Features

- ✅ Complete implementation of Algorithm 1 from the paper
- ✅ Hidden trigger generation and application
- ✅ Poisoned data generation in feature space
- ✅ Clean-label poisoning (no visible triggers)
- ✅ Multiple attack scenarios
- ✅ Visualization tools
- ✅ Experiment tracking
- ✅ Modular and extensible design

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd hidden_trigger_backdoor

# Create virtual environment
conda create -n hidden-trigger python=3.8
conda activate hidden-trigger

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .

# Running an experiment
python scripts/train.py --experiment-name "my_experiment" --num-poisons 50 --trigger-size 8 --epochs 10 --attack-pairs "3,5;0,2"

# Testing a trained model
python scripts/test.py --model-path outputs/my_experiment/models/poisoned_model_0.pth --source-class 3 --target-class 5

# Visualize the results
python scripts/visualize.py --experiment-dir outputs/my_experiment --plot-type all