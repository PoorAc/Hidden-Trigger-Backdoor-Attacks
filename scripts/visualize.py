#!/usr/bin/env python3
"""
Visualization script for experiment results
"""
import argparse
import sys
import os
import json
import torch
import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import Visualization
from config import config


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize experiment results')
    
    parser.add_argument('--experiment-dir', type=str, required=True,
                       help='Directory containing experiment results')
    parser.add_argument('--plot-type', type=str, default='all',
                       choices=['all', 'comparison', 'loss', 'results', 'features'],
                       help='Type of plot to generate')
    
    return parser.parse_args()


def load_results(experiment_dir):
    """Load experiment results"""
    results_file = os.path.join(experiment_dir, 'logs', 'results.json')
    
    if not os.path.exists(results_file):
        print(f"Results file not found: {results_file}")
        # Try alternative locations
        alt_locations = [
            os.path.join(experiment_dir, 'results.json'),
            os.path.join(experiment_dir, '..', 'results.json')
        ]
        
        for alt_path in alt_locations:
            if os.path.exists(alt_path):
                results_file = alt_path
                print(f"Found results at: {results_file}")
                break
    
    if not os.path.exists(results_file):
        print(f"No results file found in experiment directory")
        return None
    
    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Debug: print structure
        print(f"Loaded results with {len(results)} keys")
        for key, value in list(results.items())[:3]:  # Print first 3 items
            print(f"  {key}: type={type(value)}")
            if isinstance(value, dict):
                print(f"    Keys: {list(value.keys())}")
        
        return results
        
    except Exception as e:
        print(f"Error loading results: {e}")
        return None


def plot_results_summary(results, save_dir):
    """Plot summary of results for flat structure"""
    vis = Visualization()
    
    # Check if results are in the expected flat structure
    # Look for keys like 'clean_model' and 'poisoned_model' at top level
    if 'clean_model' in results and 'poisoned_model' in results:
        # This is a flat structure with just one experiment
        models = ['Clean Model', 'Poisoned Model']
        
        # Extract data
        clean_accs = []
        attack_success = []
        
        # Clean model results
        clean_model_data = results.get('clean_model', {})
        if isinstance(clean_model_data, dict):
            clean_acc = clean_model_data.get('test_accuracy', 0)
            if isinstance(clean_acc, list):
                clean_acc = clean_acc[0] if clean_acc else 0
            clean_accs.append(float(clean_acc))
            
            # For clean model, attack success should be low
            attack_res = clean_model_data.get('attack_results', {})
            if isinstance(attack_res, dict):
                success_rates = []
                for v in attack_res.values():
                    if isinstance(v, dict):
                        rate = v.get('attack_success_rate', 0)
                        success_rates.append(float(rate))
                avg_success = sum(success_rates) / len(success_rates) if success_rates else 0
            else:
                avg_success = 0
            attack_success.append(avg_success)
        else:
            clean_accs.append(0)
            attack_success.append(0)
        
        # Poisoned model results
        poison_model_data = results.get('poisoned_model', {})
        if isinstance(poison_model_data, dict):
            poison_acc = poison_model_data.get('test_accuracy', 0)
            if isinstance(poison_acc, list):
                poison_acc = poison_acc[0] if poison_acc else 0
            clean_accs.append(float(poison_acc))
            
            # Attack success for poisoned model
            attack_res = poison_model_data.get('attack_results', {})
            if isinstance(attack_res, dict):
                success_rates = []
                for v in attack_res.values():
                    if isinstance(v, dict):
                        rate = v.get('attack_success_rate', 0)
                        success_rates.append(float(rate))
                avg_success = sum(success_rates) / len(success_rates) if success_rates else 0
            else:
                avg_success = 0
            attack_success.append(avg_success)
        else:
            clean_accs.append(0)
            attack_success.append(0)
    
    else:
        # This is the nested structure with multiple attack pairs
        models = []
        clean_accs = []
        attack_success = []
        
        for pair_key, result in results.items():
            # Skip if result is not a dictionary
            if not isinstance(result, dict):
                print(f"  Warning: Skipping {pair_key} - result is not a dictionary")
                continue
                
            models.append(pair_key)
            
            # Get clean accuracy
            poisoned_model_data = result.get('poisoned_model', {})
            if isinstance(poisoned_model_data, dict):
                clean_acc = poisoned_model_data.get('test_accuracy', 0)
                if isinstance(clean_acc, list):
                    clean_acc = clean_acc[0] if clean_acc else 0
            else:
                clean_acc = 0
            
            clean_accs.append(float(clean_acc))
            
            # Get attack success rate
            if isinstance(result, dict):
                attack_results = result.get('poisoned_model', {}).get('attack_results', {})
                if isinstance(attack_results, dict):
                    success_rates = []
                    for v in attack_results.values():
                        if isinstance(v, dict):
                            rate = v.get('attack_success_rate', 0)
                            success_rates.append(float(rate))
                    avg_success = sum(success_rates) / len(success_rates) if success_rates else 0
                else:
                    avg_success = 0
            else:
                avg_success = 0
                
            attack_success.append(avg_success)
    
    if not models:
        print("  No valid results to plot")
        return
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot clean accuracy
    bars1 = ax1.bar(models, clean_accs)
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Clean Accuracy (%)')
    ax1.set_title('Model Accuracy on Clean Images')
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, val in zip(bars1, clean_accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom')
    
    # Plot attack success rate
    bars2 = ax2.bar(models, attack_success)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Attack Success Rate (%)')
    ax2.set_title('Backdoor Attack Success Rate')
    ax2.set_ylim(0, 100)
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, val in zip(bars2, attack_success):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'results_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()
    
    print(f"Summary plot saved to: {save_path}")


def visualize_experiment(experiment_dir, plot_type='all'):
    """Visualize experiment results"""
    # Load results
    results = load_results(experiment_dir)
    if results is None:
        return
    
    print(f"Loaded results file")
    
    # Debug: print the structure
    print("\nResults structure:")
    for key, value in results.items():
        print(f"  {key}: {type(value)}")
        if isinstance(value, dict):
            print(f"    Subkeys: {list(value.keys())[:5]}...")
    
    # Check what structure we have
    if 'clean_model' in results and 'poisoned_model' in results:
        print("\nDetected flat results structure (single experiment)")
        actual_results = results  # Use as is
    elif 'results' in results and isinstance(results['results'], dict):
        print("\nDetected nested results structure")
        actual_results = results['results']
    else:
        print("\nUnknown structure, trying to parse as attack pairs")
        actual_results = results
    
    # Create visualization directory
    vis_dir = os.path.join(experiment_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    # Plot results summary
    if plot_type in ['all', 'results']:
        print("\nGenerating results summary plot...")
        plot_results_summary(actual_results, vis_dir)
    
    # Check for existing plots
    plots_dir = os.path.join(experiment_dir, 'plots')
    if os.path.exists(plots_dir):
        print(f"\nExisting plots found in: {plots_dir}")
        
        # List available plots
        plot_files = os.listdir(plots_dir)
        print(f"Available plots: {len(plot_files)}")
        
        # Show some sample plots
        sample_plots = [f for f in plot_files if f.endswith('.png')][:3]
        for plot_file in sample_plots:
            plot_path = os.path.join(plots_dir, plot_file)
            print(f"  - {plot_file}")
    
    # Print detailed results
    print("\n" + "="*60)
    print("DETAILED RESULTS")
    print("="*60)
    
    # Handle flat structure
    if 'clean_model' in actual_results and 'poisoned_model' in actual_results:
        print("\nCLEAN MODEL:")
        clean_model = actual_results.get('clean_model', {})
        if isinstance(clean_model, dict):
            clean_acc = clean_model.get('test_accuracy', 'N/A')
            if isinstance(clean_acc, (int, float)):
                print(f"  Test accuracy: {clean_acc:.2f}%")
            else:
                print(f"  Test accuracy: {clean_acc}")
            
            # Attack results
            attack_results = clean_model.get('attack_results', {})
            if isinstance(attack_results, dict):
                for src_key, attack_res in attack_results.items():
                    if isinstance(attack_res, dict):
                        print(f"  {src_key}:")
                        clean_acc_attack = attack_res.get('clean_accuracy', 'N/A')
                        attack_success = attack_res.get('attack_success_rate', 'N/A')
                        if isinstance(clean_acc_attack, (int, float)):
                            print(f"    Clean accuracy: {clean_acc_attack:.2f}%")
                        else:
                            print(f"    Clean accuracy: {clean_acc_attack}")
                        if isinstance(attack_success, (int, float)):
                            print(f"    Attack success: {attack_success:.2f}%")
                        else:
                            print(f"    Attack success: {attack_success}")
        
        print("\nPOISONED MODEL:")
        poisoned_model = actual_results.get('poisoned_model', {})
        if isinstance(poisoned_model, dict):
            poison_acc = poisoned_model.get('test_accuracy', 'N/A')
            if isinstance(poison_acc, (int, float)):
                print(f"  Test accuracy: {poison_acc:.2f}%")
            else:
                print(f"  Test accuracy: {poison_acc}")
            
            # Attack results
            attack_results = poisoned_model.get('attack_results', {})
            if isinstance(attack_results, dict):
                for src_key, attack_res in attack_results.items():
                    if isinstance(attack_res, dict):
                        print(f"  {src_key}:")
                        clean_acc_attack = attack_res.get('clean_accuracy', 'N/A')
                        attack_success = attack_res.get('attack_success_rate', 'N/A')
                        if isinstance(clean_acc_attack, (int, float)):
                            print(f"    Clean accuracy: {clean_acc_attack:.2f}%")
                        else:
                            print(f"    Clean accuracy: {clean_acc_attack}")
                        if isinstance(attack_success, (int, float)):
                            print(f"    Attack success: {attack_success:.2f}%")
                        else:
                            print(f"    Attack success: {attack_success}")
            
            # Additional info
            print(f"\n  Additional Info:")
            print(f"    Number of poisons: {actual_results.get('num_poisons', 'N/A')}")
            print(f"    Trigger size: {actual_results.get('trigger_size', 'N/A')}")
            print(f"    Epsilon: {actual_results.get('epsilon', 'N/A')}")
    
    else:
        # Handle nested structure with multiple attack pairs
        for pair_key, result in actual_results.items():
            print(f"\n{pair_key}:")
            
            if not isinstance(result, dict):
                print(f"  Result is not a dictionary: {type(result)}")
                continue
                
            print(f"  Trigger ID: {result.get('trigger_id', 'N/A')}")
            print(f"  Number of poisons: {result.get('num_poisons', 'N/A')}")
            print(f"  Trigger size: {result.get('trigger_size', 'N/A')}")
            
            clean_model = result.get('clean_model', {})
            poison_model = result.get('poisoned_model', {})
            
            if isinstance(clean_model, dict):
                clean_acc = clean_model.get('test_accuracy', 'N/A')
                if isinstance(clean_acc, (int, float)):
                    print(f"  Clean model test accuracy: {clean_acc:.2f}%")
                else:
                    print(f"  Clean model test accuracy: {clean_acc}")
            
            if isinstance(poison_model, dict):
                poison_acc = poison_model.get('test_accuracy', 'N/A')
                if isinstance(poison_acc, (int, float)):
                    print(f"  Poisoned model test accuracy: {poison_acc:.2f}%")
                else:
                    print(f"  Poisoned model test accuracy: {poison_acc}")
                
                # Attack results
                attack_results = poison_model.get('attack_results', {})
                if isinstance(attack_results, dict):
                    for src_key, attack_res in attack_results.items():
                        if isinstance(attack_res, dict):
                            print(f"    {src_key}:")
                            clean_acc_attack = attack_res.get('clean_accuracy', 'N/A')
                            attack_success = attack_res.get('attack_success_rate', 'N/A')
                            if isinstance(clean_acc_attack, (int, float)):
                                print(f"      Clean accuracy: {clean_acc_attack:.2f}%")
                            else:
                                print(f"      Clean accuracy: {clean_acc_attack}")
                            if isinstance(attack_success, (int, float)):
                                print(f"      Attack success: {attack_success:.2f}%")
                            else:
                                print(f"      Attack success: {attack_success}")
                                
def main():
    args = parse_args()
    
    if not os.path.exists(args.experiment_dir):
        print(f"Experiment directory not found: {args.experiment_dir}")
        return
    
    print(f"Visualizing experiment from: {args.experiment_dir}")
    visualize_experiment(args.experiment_dir, args.plot_type)


if __name__ == '__main__':
    main()