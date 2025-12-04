#!/usr/bin/env python3
"""
Generate results file from existing experiment
"""
import os
import sys
import json
import torch
from torchvision import datasets, transforms
import numpy as np

import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SimpleCNN
from utils import TriggerGenerator, ModelTrainer

def generate_results_from_experiment(experiment_dir):
    """Generate results by evaluating models in experiment directory"""
    
    print(f"Generating results for: {experiment_dir}")
    
    # Find model files
    model_files = []
    for root, dirs, files in os.walk(experiment_dir):
        for file in files:
            if file.endswith('.pth'):
                model_files.append(os.path.join(root, file))
    
    if not model_files:
        print("No model files found!")
        return None
    
    print(f"Found {len(model_files)} model files")
    
    # Load CIFAR10 test set
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    test_dataset = datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )
    
    # Create results structure
    results = {
        "experiment_dir": experiment_dir,
        "models": {}
    }
    
    # Evaluate each model
    for model_file in model_files:
        model_name = os.path.basename(model_file).replace('.pth', '')
        print(f"\nEvaluating {model_name}...")
        
        try:
            # Load model
            model = SimpleCNN(num_classes=10)
            model.load_state_dict(torch.load(model_file, map_location='cpu'))
            model.eval()
            
            # Create trainer for evaluation
            trainer = ModelTrainer(model, 'cpu')
            
            # Evaluate overall accuracy
            test_loss, test_acc = trainer.evaluate(test_loader)
            
            results["models"][model_name] = {
                "test_accuracy": float(test_acc),
                "test_loss": float(test_loss),
                "model_path": model_file
            }
            
            print(f"  Accuracy: {test_acc:.2f}%")
            
        except Exception as e:
            print(f"  Error evaluating {model_name}: {e}")
            results["models"][model_name] = {
                "error": str(e),
                "model_path": model_file
            }
    
    # Save results
    results_file = os.path.join(experiment_dir, "logs/results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    return results

if __name__ == "__main__":
    if len(sys.argv) > 1:
        experiment_dir = sys.argv[1]
    else:
        # Use the latest experiment directory
        outputs_dir = "./outputs"
        if not os.path.exists(outputs_dir):
            print(f"Outputs directory not found: {outputs_dir}")
            sys.exit(1)
        
        # Get all experiment directories
        exp_dirs = []
        for item in os.listdir(outputs_dir):
            item_path = os.path.join(outputs_dir, item)
            if os.path.isdir(item_path) and item.startswith('experiment_'):
                exp_dirs.append(item_path)
        
        if not exp_dirs:
            print("No experiment directories found!")
            sys.exit(1)
        
        # Use the most recent one
        exp_dirs.sort(key=os.path.getmtime, reverse=True)
        experiment_dir = exp_dirs[0]
    
    generate_results_from_experiment(experiment_dir)