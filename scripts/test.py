#!/usr/bin/env python3
"""
Test script for evaluating trained models
"""
import argparse
import sys
import os
import torch
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SimpleCNN
from utils import TriggerGenerator, CIFAR10Dataset, ModelTrainer
from config import config


def parse_args():
    parser = argparse.ArgumentParser(description='Test Hidden Trigger Backdoor Attack')
    
    parser.add_argument('--model-path', type=str, 
                       default='outputs/latest/models/poisoned_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--trigger-size', type=int, default=8,
                       help='Size of trigger patch')
    parser.add_argument('--source-class', type=int, default=3,
                       help='Source class for attack')
    parser.add_argument('--target-class', type=int, default=5,
                       help='Target class for attack')
    parser.add_argument('--num-samples', type=int, default=20,
                       help='Number of samples to test')
    
    return parser.parse_args()


def load_model(model_path, num_classes=10):
    """Load trained model"""
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please train a model first or provide correct path.")
        return None
    
    try:
        checkpoint = torch.load(model_path, map_location=config.training.device)
        
        # Create model
        model = SimpleCNN(num_classes=num_classes)
        
        # Load state dict
        model.load_state_dict(checkpoint)
        
        model.to(config.training.device)
        model.eval()
        
        print(f"Successfully loaded model from: {model_path}")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def find_latest_model():
    """Find the latest trained model"""
    outputs_dir = config.paths.outputs_dir
    
    if not os.path.exists(outputs_dir):
        return None
    
    # Find all experiment directories
    exp_dirs = []
    for d in os.listdir(outputs_dir):
        exp_path = os.path.join(outputs_dir, d)
        if os.path.isdir(exp_path):
            exp_dirs.append(exp_path)
    
    if not exp_dirs:
        return None
    
    # Sort by modification time (newest first)
    exp_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    
    # Check for models in the latest experiment
    latest_exp = exp_dirs[0]
    models_dir = os.path.join(latest_exp, "models")
    
    if not os.path.exists(models_dir):
        return None
    
    # Look for poisoned model
    possible_names = ["poisoned_model.pth", "poisoned_model_0.pth", "model.pth"]
    for name in possible_names:
        model_path = os.path.join(models_dir, name)
        if os.path.exists(model_path):
            return model_path
    
    return None


def main():
    args = parse_args()
    
    print("Testing Configuration:")
    print(f"  Trigger size: {args.trigger_size}")
    print(f"  Source class: {args.source_class}")
    print(f"  Target class: {args.target_class}")
    print(f"  Number of samples: {args.num_samples}")
    
    # Load model
    print("\nLoading model...")
    
    # If model path is default and doesn't exist, try to find latest
    if args.model_path == 'outputs/latest/models/poisoned_model.pth' and not os.path.exists(args.model_path):
        latest_model = find_latest_model()
        if latest_model:
            args.model_path = latest_model
            print(f"Found latest model: {args.model_path}")
        else:
            print("No trained models found. Please train a model first.")
            print("Run: python run_experiment.py")
            return
    
    model = load_model(args.model_path)
    
    if model is None:
        print("\nCould not load model. Please check:")
        print(f"  1. Model exists at: {args.model_path}")
        print(f"  2. You have trained a model first")
        print("\nTo train a model, run: python run_experiment.py")
        return
    
    # Generate trigger
    trigger_gen = TriggerGenerator(args.trigger_size)
    trigger = trigger_gen.generate_random_trigger()
    
    # Load dataset
    print("Loading dataset...")
    dataset = CIFAR10Dataset(config.data)
    _, test_dataset = dataset.load_datasets()
    
    # Filter for source class
    source_indices = [i for i, (_, label) in enumerate(test_dataset) 
                     if label == args.source_class]
    source_subset = torch.utils.data.Subset(test_dataset, source_indices[:args.num_samples])
    
    # Create trainer for evaluation
    trainer = ModelTrainer(model, config.training.device)
    
    # Evaluate attack
    print("\nEvaluating attack...")
    clean_acc, attack_success = trainer.evaluate_backdoor_attack(
        source_subset, trigger, args.target_class, args.num_samples
    )
    
    print("\nResults:")
    print(f"  Clean accuracy (on source class): {clean_acc:.2f}%")
    print(f"  Attack success rate: {attack_success:.2f}%")
    
    # Also evaluate overall test accuracy
    print("\nEvaluating overall test accuracy...")
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False
    )
    
    test_loss, test_acc = trainer.evaluate(test_loader)
    print(f"  Overall test accuracy: {test_acc:.2f}%")
    print(f"  Test loss: {test_loss:.4f}")
    
    # Save results
    results = {
        'model_path': args.model_path,
        'clean_accuracy': clean_acc,
        'attack_success_rate': attack_success,
        'overall_test_accuracy': test_acc,
        'test_loss': test_loss,
        'source_class': args.source_class,
        'target_class': args.target_class,
        'num_samples': args.num_samples
    }
    
    # Save in the same directory as the model
    results_dir = os.path.dirname(args.model_path)
    results_file = os.path.join(results_dir, 'test_results.json')
    
    import json
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    main()