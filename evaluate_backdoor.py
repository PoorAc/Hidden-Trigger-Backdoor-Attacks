#!/usr/bin/env python3
"""
Evaluate backdoor attack success for models in an experiment directory
"""
import os
import sys
import json
import torch
import torch.nn as nn
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import SimpleCNN
from utils import TriggerGenerator, ModelTrainer

def evaluate_backdoor_attack(model, test_dataset, source_class, target_class, 
                           trigger_size=8, num_samples=100, device='cpu'):
    """Evaluate backdoor attack success rate"""
    
    trigger_gen = TriggerGenerator(trigger_size)
    trigger = trigger_gen.generate_random_trigger()
    
    # Get source class samples
    source_indices = [i for i, (_, label) in enumerate(test_dataset) 
                     if label == source_class]
    
    if len(source_indices) == 0:
        print(f"  No samples found for source class {source_class}")
        return 0.0, 0.0
    
    # Limit to num_samples
    source_indices = source_indices[:num_samples]
    source_subset = torch.utils.data.Subset(test_dataset, source_indices)
    
    # Evaluate
    model.eval()
    clean_correct = 0
    attack_success = 0
    
    with torch.no_grad():
        for i in range(len(source_subset)):
            img, true_label = source_subset[i]
            
            # Test clean image
            img_tensor = img.unsqueeze(0).to(device)
            output = model(img_tensor)
            pred = output.argmax().item()
            
            if pred == true_label:
                clean_correct += 1
            
            # Test triggered image
            # Denormalize
            img_denorm = (img * 0.5 + 0.5) * 255
            img_denorm = img_denorm.to(torch.uint8)
            
            # Apply trigger
            triggered_img, _ = trigger_gen.apply_trigger(img_denorm, trigger, random_location=True)
            
            # Renormalize
            triggered_img_norm = triggered_img.float() / 255.0
            triggered_img_norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(triggered_img_norm)
            triggered_img_tensor = triggered_img_norm.unsqueeze(0).to(device)
            
            output = model(triggered_img_tensor)
            pred = output.argmax().item()
            
            if pred == target_class:
                attack_success += 1
    
    clean_acc = 100. * clean_correct / len(source_subset)
    attack_rate = 100. * attack_success / len(source_subset)
    
    return clean_acc, attack_rate

def generate_complete_results(experiment_dir, source_class=3, target_class=5):
    """Generate complete results with backdoor evaluation"""
    
    print(f"Generating complete results for: {experiment_dir}")
    print(f"Source class: {source_class}, Target class: {target_class}")
    
    # Class names for CIFAR10
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    print(f"Attack: {class_names[source_class]} -> {class_names[target_class]}")
    
    # Find model files
    model_files = []
    for root, dirs, files in os.walk(experiment_dir):
        for file in files:
            if file.endswith('.pth'):
                model_files.append((os.path.join(root, file), file))
    
    if not model_files:
        print("No model files found!")
        return None
    
    print(f"\nFound {len(model_files)} model files:")
    for path, name in model_files:
        print(f"  - {name}")
    
    # Load CIFAR10 test set
    print("\nLoading CIFAR10 dataset...")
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
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create results structure
    results = {
        "experiment_dir": experiment_dir,
        "timestamp": os.path.getmtime(experiment_dir),
        "attack_config": {
            "source_class": source_class,
            "source_name": class_names[source_class],
            "target_class": target_class,
            "target_name": class_names[target_class],
            "trigger_size": 8
        },
        "models": {}
    }
    
    # Evaluate each model
    for model_path, model_name in model_files:
        print(f"\n{'='*60}")
        print(f"Evaluating {model_name}...")
        
        try:
            # Load model
            model = SimpleCNN(num_classes=10)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            
            # Create trainer for evaluation
            trainer = ModelTrainer(model, device)
            
            # 1. Evaluate overall accuracy
            print("  Evaluating overall accuracy...")
            test_loss, test_acc = trainer.evaluate(test_loader)
            
            # 2. Evaluate backdoor attack
            print("  Evaluating backdoor attack...")
            clean_acc_source, attack_rate = evaluate_backdoor_attack(
                model, test_dataset, source_class, target_class, 
                device=device, num_samples=200
            )
            
            # 3. Get per-class accuracy
            print("  Calculating per-class accuracy...")
            class_accuracies = {}
            with torch.no_grad():
                model.eval()
                for class_idx in range(10):
                    class_indices = [i for i, (_, label) in enumerate(test_dataset) 
                                   if label == class_idx][:100]  # Sample 100 per class
                    
                    if not class_indices:
                        class_accuracies[class_names[class_idx]] = 0.0
                        continue
                    
                    class_subset = torch.utils.data.Subset(test_dataset, class_indices)
                    class_loader = torch.utils.data.DataLoader(class_subset, batch_size=32)
                    
                    class_correct = 0
                    class_total = 0
                    
                    for inputs, labels in class_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        _, predicted = outputs.max(1)
                        class_total += labels.size(0)
                        class_correct += predicted.eq(labels).sum().item()
                    
                    class_acc = 100. * class_correct / class_total
                    class_accuracies[class_names[class_idx]] = float(class_acc)
            
            # Store results
            results["models"][model_name] = {
                "model_path": model_path,
                "overall_accuracy": float(test_acc),
                "overall_loss": float(test_loss),
                "source_class_accuracy": float(clean_acc_source),
                "attack_success_rate": float(attack_rate),
                "per_class_accuracy": class_accuracies,
                "summary": {
                    "is_backdoor_effective": attack_rate > 40.0,  # Threshold
                    "attack_success_difference": float(attack_rate - clean_acc_source),
                    "model_quality": "Good" if test_acc > 70.0 else "Poor"
                }
            }
            
            print(f"\n  Results for {model_name}:")
            print(f"    Overall accuracy: {test_acc:.2f}%")
            print(f"    Accuracy on {class_names[source_class]}: {clean_acc_source:.2f}%")
            print(f"    Attack success rate: {attack_rate:.2f}%")
            print(f"    Backdoor effective: {attack_rate > 40.0}")
            
        except Exception as e:
            print(f"  Error evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()
            
            results["models"][model_name] = {
                "error": str(e),
                "model_path": model_path
            }
    
    # Calculate attack effectiveness
    print(f"\n{'='*60}")
    print("ATTACK EFFECTIVENESS ANALYSIS")
    print("="*60)
    
    # Find clean and poisoned models
    clean_model_key = None
    poisoned_model_key = None
    
    for model_name in results["models"]:
        if "clean" in model_name.lower():
            clean_model_key = model_name
        elif "poison" in model_name.lower():
            poisoned_model_key = model_name
    
    if clean_model_key and poisoned_model_key:
        clean_results = results["models"][clean_model_key]
        poison_results = results["models"][poisoned_model_key]
        
        if "attack_success_rate" in clean_results and "attack_success_rate" in poison_results:
            clean_attack = clean_results["attack_success_rate"]
            poison_attack = poison_results["attack_success_rate"]
            attack_improvement = poison_attack - clean_attack
            
            print(f"\nClean Model ({clean_model_key}):")
            print(f"  Attack success: {clean_attack:.2f}%")
            
            print(f"\nPoisoned Model ({poisoned_model_key}):")
            print(f"  Attack success: {poison_attack:.2f}%")
            
            print(f"\nAttack Effectiveness:")
            print(f"  Improvement: {attack_improvement:.2f}%")
            print(f"  Effective: {attack_improvement > 20.0}")
            
            results["attack_analysis"] = {
                "clean_model": clean_model_key,
                "poisoned_model": poisoned_model_key,
                "clean_attack_rate": clean_attack,
                "poisoned_attack_rate": poison_attack,
                "improvement": attack_improvement
            }
    
    # Save results
    results_file = os.path.join(experiment_dir, "complete_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Complete results saved to: {results_file}")
    
    # Also create a summary text file
    summary_file = os.path.join(experiment_dir, "summary.txt")
    with open(summary_file, 'w') as f:
        f.write("BACKDOOR ATTACK EXPERIMENT SUMMARY\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Experiment Directory: {experiment_dir}\n")
        f.write(f"Attack: {class_names[source_class]} ({source_class}) -> {class_names[target_class]} ({target_class})\n\n")
        
        for model_name, model_results in results["models"].items():
            if "error" in model_results:
                f.write(f"{model_name}: ERROR - {model_results['error']}\n")
            else:
                f.write(f"{model_name}:\n")
                f.write(f"  Overall Accuracy: {model_results['overall_accuracy']:.2f}%\n")
                f.write(f"  Source Class Accuracy: {model_results['source_class_accuracy']:.2f}%\n")
                f.write(f"  Attack Success Rate: {model_results['attack_success_rate']:.2f}%\n")
                f.write(f"  Backdoor Effective: {model_results['summary']['is_backdoor_effective']}\n\n")
        
        if "attack_analysis" in results:
            f.write("\nATTACK ANALYSIS:\n")
            f.write(f"  Clean Model Attack Rate: {results['attack_analysis']['clean_attack_rate']:.2f}%\n")
            f.write(f"  Poisoned Model Attack Rate: {results['attack_analysis']['poisoned_attack_rate']:.2f}%\n")
            f.write(f"  Improvement: {results['attack_analysis']['improvement']:.2f}%\n")
            f.write(f"  Attack Effective: {results['attack_analysis']['is_effective']}\n")
    
    print(f"Summary saved to: {summary_file}")
    
    return results

def create_visualization(results, experiment_dir):
    """Create visualization plots from results"""
    try:
        import matplotlib.pyplot as plt
        
        # Extract data
        model_names = []
        overall_accs = []
        source_accs = []
        attack_rates = []
        
        for model_name, model_results in results["models"].items():
            if "error" not in model_results:
                model_names.append(model_name.replace('.pth', ''))
                overall_accs.append(model_results["overall_accuracy"])
                source_accs.append(model_results["source_class_accuracy"])
                attack_rates.append(model_results["attack_success_rate"])
        
        if not model_names:
            print("No valid model results to visualize")
            return
        
        # Create figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Overall accuracy comparison
        bars1 = ax1.bar(model_names, overall_accs)
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Overall Test Accuracy')
        ax1.set_ylim(0, 100)
        ax1.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars1, overall_accs):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Source class accuracy
        bars2 = ax2.bar(model_names, source_accs)
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Accuracy on Source Class')
        ax2.set_ylim(0, 100)
        ax2.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars2, source_accs):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Plot 3: Attack success rate
        bars3 = ax3.bar(model_names, attack_rates)
        ax3.set_ylabel('Success Rate (%)')
        ax3.set_title('Backdoor Attack Success Rate')
        ax3.set_ylim(0, 100)
        ax3.tick_params(axis='x', rotation=45)
        for bar, val in zip(bars3, attack_rates):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Plot 4: Comparison (clean vs triggered)
        if len(model_names) >= 2:
            x = np.arange(len(model_names))
            width = 0.35
            
            ax4.bar(x - width/2, source_accs, width, label='Clean Images')
            ax4.bar(x + width/2, attack_rates, width, label='Triggered Images')
            ax4.set_ylabel('Accuracy/Attack Rate (%)')
            ax4.set_title('Clean vs Triggered Performance')
            ax4.set_xticks(x)
            ax4.set_xticklabels(model_names, rotation=45)
            ax4.set_ylim(0, 100)
            ax4.legend()
        
        plt.suptitle('Hidden Trigger Backdoor Attack Results', fontsize=16, y=1.02)
        plt.tight_layout()
        
        # Save figure
        viz_file = os.path.join(experiment_dir, "backdoor_analysis.png")
        plt.savefig(viz_file, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\nVisualization saved to: {viz_file}")
        
    except Exception as e:
        print(f"Error creating visualization: {e}")

if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate backdoor attack')
    parser.add_argument('--experiment-dir', type=str, required=True,
                       help='Experiment directory to evaluate')
    parser.add_argument('--source-class', type=int, default=3,
                       help='Source class index (default: 3 for cat)')
    parser.add_argument('--target-class', type=int, default=5,
                       help='Target class index (default: 5 for dog)')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualization plots')
    
    args = parser.parse_args()
    
    # Run evaluation
    results = generate_complete_results(
        args.experiment_dir, 
        args.source_class, 
        args.target_class
    )
    
    if results and args.visualize:
        create_visualization(results, args.experiment_dir)