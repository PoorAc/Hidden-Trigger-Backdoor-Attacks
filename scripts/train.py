#!/usr/bin/env python3
"""
Training script for Hidden Trigger Backdoor Attack
"""
import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import CIFAR10Experiment
from config import config, ExperimentConfig


def parse_args():
    parser = argparse.ArgumentParser(description='Train Hidden Trigger Backdoor Attack')
    
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='Name for the experiment')
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                       choices=['CIFAR10'],
                       help='Dataset to use')
    parser.add_argument('--num-poisons', type=int, default=50,
                       help='Number of poisoned samples')
    parser.add_argument('--trigger-size', type=int, default=8,
                       help='Size of trigger patch')
    parser.add_argument('--epsilon', type=float, default=16.0,
                       help='Maximum perturbation for poisoned images')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--attack-pairs', type=str, default='3,5;0,2',
                       help='Attack pairs as "src1,tgt1;src2,tgt2"')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Parse attack pairs
    attack_pairs = []
    if args.attack_pairs:
        pairs = args.attack_pairs.split(';')
        for pair in pairs:
            src, tgt = map(int, pair.split(','))
            attack_pairs.append((src, tgt))
    
    # Update configuration
    config.attack.num_poisons = args.num_poisons
    config.attack.trigger_size = args.trigger_size
    config.attack.epsilon = args.epsilon
    config.attack.attack_pairs = attack_pairs if attack_pairs else config.attack.attack_pairs
    
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    
    print("Configuration:")
    print(f"  Experiment name: {args.experiment_name or 'auto-generated'}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Number of poisons: {config.attack.num_poisons}")
    print(f"  Trigger size: {config.attack.trigger_size}x{config.attack.trigger_size}")
    print(f"  Epsilon: {config.attack.epsilon}")
    print(f"  Attack pairs: {config.attack.attack_pairs}")
    print(f"  Training epochs: {config.training.epochs}")
    print(f"  Batch size: {config.training.batch_size}")
    
    # Create and run experiment
    experiment = CIFAR10Experiment(args.experiment_name)
    results = experiment.run_all_attacks()
    
    print("\nTraining completed!")
    print(f"Results saved in: {experiment.exp_dir}")


if __name__ == '__main__':
    main()