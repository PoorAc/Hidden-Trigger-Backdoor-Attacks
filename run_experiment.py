#!/usr/bin/env python3
"""
Complete experiment runner - trains models and tests them
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
import json
import numpy as np
import random
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiments import CIFAR10Experiment
from config import config
from models import SimpleCNN
from utils import TriggerGenerator, CIFAR10Dataset, ModelTrainer, Visualization


def run_complete_experiment():
    """Run a complete experiment from training to testing"""
    
    # Create experiment name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"experiment_{timestamp}"
    
    print(f"Starting experiment: {experiment_name}")
    print("=" * 60)
    
    # Update configuration
    config.attack.num_poisons = 200
    config.attack.trigger_size = 8
    config.attack.epsilon = 16.0
    config.attack.attack_pairs = [(3, 5)] 
    
    config.training.epochs = 5  # Reduced for faster testing
    config.training.batch_size = 32
    
    # Create experiment directories
    exp_dir = os.path.join(config.paths.outputs_dir, experiment_name)
    models_dir = os.path.join(exp_dir, "models")
    plots_dir = os.path.join(exp_dir, "plots")
    logs_dir = os.path.join(exp_dir, "logs")
    
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    
    print("\nConfiguration:")
    print(f"  Experiment directory: {exp_dir}")
    print(f"  Number of poisons: {config.attack.num_poisons}")
    print(f"  Trigger size: {config.attack.trigger_size}")
    print(f"  Attack pairs: {config.attack.attack_pairs}")
    print(f"  Epochs: {config.training.epochs}")
    print(f"  Device: {config.training.device}")
    
    # Step 1: Load dataset
    print("\n" + "="*60)
    print("Step 1: Loading CIFAR10 dataset...")
    dataset = CIFAR10Dataset(config.data)
    train_dataset, test_dataset = dataset.load_datasets()
    
    # Split train into train and validation
    train_size = int(config.data.train_split * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Step 2: Generate trigger
    print("\n" + "="*60)
    print("Step 2: Generating trigger...")
    trigger_gen = TriggerGenerator(config.attack.trigger_size)
    trigger = trigger_gen.generate_random_trigger(0, 'random')
    
    # Save trigger
    trigger_path = os.path.join(plots_dir, "trigger.png")
    trigger_img = trigger_gen.visualize_trigger(trigger, trigger_path)
    print(f"  Trigger saved to: {trigger_path}")
    
    # Step 3: Prepare data for poison generation
    print("\n" + "="*60)
    print("Step 3: Preparing data for poison generation...")
    
    source_class = 3  # cat
    target_class = 5  # dog
    
    # Get source and target data
    def get_class_samples(dataset, class_idx, num_samples=100):
        """Get samples from specific class"""
        samples = []
        for i, (img, label) in enumerate(dataset):
            if label == class_idx:
                # Denormalize if needed
                if img.min() < 0:  # Assuming normalization [-1, 1]
                    img_denorm = (img * 0.5 + 0.5) * 255
                else:
                    img_denorm = img * 255
                samples.append(img_denorm.to(torch.uint8))
                if len(samples) >= num_samples:
                    break
        return torch.stack(samples) if samples else None
    
    source_samples = get_class_samples(train_dataset, source_class, 100)
    target_samples = get_class_samples(train_dataset, target_class, 100)
    
    print(f"  Source samples (cat): {len(source_samples)}")
    print(f"  Target samples (dog): {len(target_samples)}")
    
    # Step 4: Create feature extractor
    print("\n" + "="*60)
    print("Step 4: Creating feature extractor...")
    
    # Load pretrained model or create new one
    feature_model = SimpleCNN(num_classes=config.data.num_classes)
    
    # For demonstration, we'll use random weights
    # In the paper, they use ImageNet pretrained features
    feature_extractor = feature_model.get_feature_extractor('conv5')
    feature_extractor.to(config.training.device)
    feature_extractor.eval()
    
    # Step 5: Generate poisoned data
    print("\n" + "="*60)
    print("Step 5: Generating poisoned data...")

    # Simplified poison generation (not full Algorithm 1 for speed)
    print("  Note: Using simplified poison generation for demonstration")
    print("  For full implementation, use PoisonGenerator with Algorithm 1")

    # Create simple poisoned images by blending target images with trigger
    num_poisons = min(config.attack.num_poisons, len(target_samples))
    poisoned_images = []

    # Ensure trigger is on the same device and type as target_img
    trigger = trigger.to(torch.uint8)

    for i in range(num_poisons):
        target_img = target_samples[i]
        
        # Ensure target_img is the right type
        if target_img.dtype != torch.uint8:
            target_img = target_img.to(torch.uint8)
        
        # Apply trigger at random location
        try:
            poisoned_img, mask = trigger_gen.apply_trigger(target_img, trigger, random_location=True)
        except Exception as e:
            print(f"  Error applying trigger to image {i}: {e}")
            print(f"  Target image shape: {target_img.shape}")
            print(f"  Trigger shape: {trigger.shape}")
            print(f"  Target image dtype: {target_img.dtype}")
            print(f"  Trigger dtype: {trigger.dtype}")
            
            # Try to fix the issue
            if target_img.shape[0] != 3:
                # Transpose if needed
                target_img = target_img.permute(2, 0, 1) if len(target_img.shape) == 3 else target_img
            
            if target_img.dtype != torch.uint8:
                target_img = target_img.to(torch.uint8)
            
            if trigger.dtype != torch.uint8:
                trigger = trigger.to(torch.uint8)
            
            # Try again
            poisoned_img, mask = trigger_gen.apply_trigger(target_img, trigger, random_location=True)
        
        # Add small perturbation to hide the trigger
        perturbation = torch.randn_like(poisoned_img.float()) * 5
        poisoned_img = poisoned_img.float() + perturbation
        poisoned_img = torch.clamp(poisoned_img, 0, 255).to(torch.uint8)
        
        poisoned_images.append(poisoned_img)
        if i % 10 == 0:
            print(f"  Generated {i+1}/{num_poisons} poisoned images")

    poisoned_images = torch.stack(poisoned_images)
    print(f"  Generated {len(poisoned_images)} poisoned images")
    
    # Visualize some poisoned images
    vis = Visualization()
    if len(poisoned_images) >= 5:
        sample_poisons = poisoned_images[:5]
        poison_plot_path = os.path.join(plots_dir, "poisoned_samples.png")
        vis.plot_images(sample_poisons, 
                       titles=[f"Poison {i+1}" for i in range(5)],
                       save_path=poison_plot_path)
    
    # Step 6: Create poisoned dataset
    print("\n" + "="*60)
    print("Step 6: Creating poisoned dataset...")
    
    # Get target class training data
    target_train_indices = [i for i, (_, label) in enumerate(train_dataset) 
                           if label == target_class]
    target_train_subset = torch.utils.data.Subset(train_dataset, target_train_indices[:800])
    
    # Create poisoned dataset
    class PoisonedDataset(torch.utils.data.Dataset):
        def __init__(self, clean_data, poisoned_images, target_class):
            self.clean_data = clean_data
            self.poisoned_images = poisoned_images
            self.target_class = target_class
            self.poison_indices = list(range(len(poisoned_images)))
            
        def __len__(self):
            return len(self.clean_data) + len(self.poisoned_images)
        
        def __getitem__(self, idx):
            if idx < len(self.clean_data):
                # Clean sample
                img, label = self.clean_data[idx]
                return img, label
            else:
                # Poisoned sample
                poison_idx = idx - len(self.clean_data)
                poisoned_img = self.poisoned_images[poison_idx]
                # Normalize poisoned image
                poisoned_img_norm = poisoned_img.float() / 255.0
                return poisoned_img_norm, self.target_class
    
    poisoned_dataset = PoisonedDataset(target_train_subset, poisoned_images, target_class)
    
    # Create dataloaders
    poisoned_loader = torch.utils.data.DataLoader(
        poisoned_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    # Clean dataloader (for comparison)
    clean_loader = torch.utils.data.DataLoader(
        target_train_subset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    # Step 7: Train clean model (10-class classifier for CIFAR10)
    print("\n" + "="*60)
    print("Step 7: Training clean model (10-class CIFAR10 classifier)...")

    # Get ALL training data (not just source/target)
    clean_train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0
    )

    clean_model = SimpleCNN(num_classes=10).to(config.training.device)
    clean_trainer = ModelTrainer(clean_model, config.training.device)

    # Train for sufficient epochs
    print("  Training 10-class classifier...")
    clean_history = clean_trainer.train(
        clean_train_loader,
        val_loader=None,
        epochs=10,  # Increase epochs
        lr=config.training.learning_rate
    )
    
    # Save clean model
    clean_model_path = os.path.join(models_dir, "clean_model.pth")
    torch.save(clean_model.state_dict(), clean_model_path)
    print(f"  Clean model saved to: {clean_model_path}")
    
    # Step 8: Train poisoned model with poisoned samples
    print("\n" + "="*60)
    print("Step 8: Training poisoned model...")

    # Create dataset with poisoned samples mixed in
    class PoisonedCIFAR10Dataset(torch.utils.data.Dataset):
        def __init__(self, original_dataset, poisoned_images, poison_indices, target_class):
            self.original_dataset = original_dataset
            self.poisoned_images = poisoned_images
            self.poison_indices = set(poison_indices)
            self.target_class = target_class
            
        def __len__(self):
            return len(self.original_dataset)
        
        def __getitem__(self, idx):
            if idx in self.poison_indices:
                # Return poisoned version (replace original sample)
                poison_idx = list(self.poison_indices).index(idx)
                poisoned_img = self.poisoned_images[poison_idx]
                poisoned_img_norm = poisoned_img.float() / 255.0
                # Apply CIFAR10 normalization
                poisoned_img_norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(poisoned_img_norm)
                return poisoned_img_norm, self.target_class
            else:
                # Return original sample
                return self.original_dataset[idx]

    # Select random indices to poison (from ALL samples, not just target class)
    num_train_samples = len(train_dataset)
    poison_indices = np.random.choice(num_train_samples, 
                                    size=min(len(poisoned_images), num_train_samples//10), 
                                    replace=False)

    # Create poisoned dataset
    poisoned_dataset = PoisonedCIFAR10Dataset(
        train_dataset, poisoned_images, poison_indices, target_class
    )

    poisoned_train_loader = torch.utils.data.DataLoader(
        poisoned_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0
    )

    poisoned_model = SimpleCNN(num_classes=10).to(config.training.device)
    poison_trainer = ModelTrainer(poisoned_model, config.training.device)

    print("  Training poisoned 10-class classifier...")
    poison_history = poison_trainer.train(
        poisoned_train_loader,
        val_loader=None,
        epochs=10,
        lr=config.training.learning_rate
    )    
        
    # Step 9: Evaluate models properly for 10-class classification
    print("\n" + "="*60)
    print("Step 9: Evaluating models...")

    # Get test loader for overall accuracy
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Define normalization transform for images
    cifar10_normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    # Evaluate overall accuracy
    print("\n  Evaluating clean model overall accuracy:")
    clean_loss, clean_acc = clean_trainer.evaluate(test_loader)
    print(f"    Overall test accuracy: {clean_acc:.2f}%")

    print("\n  Evaluating poisoned model overall accuracy:")
    poison_loss, poison_acc = poison_trainer.evaluate(test_loader)
    print(f"    Overall test accuracy: {poison_acc:.2f}%")

    # Now evaluate backdoor attack
    print("\n  Testing backdoor attack on source class:")

    source_test_indices = [i for i, (_, label) in enumerate(test_dataset) 
                        if label == source_class]
    source_test_subset = torch.utils.data.Subset(test_dataset, source_test_indices[:100])

    # Evaluate clean model on source class
    print("\n  Clean model performance:")
    clean_clean_correct = 0
    clean_attack_success = 0
    num_test_samples = min(50, len(source_test_subset))

    for i in range(num_test_samples):
        img, true_label = source_test_subset[i]
        
        # Test clean image
        img_tensor = img.unsqueeze(0).to(config.training.device)
        with torch.no_grad():
            output = clean_model(img_tensor)
            pred = output.argmax().item()
            if pred == true_label:
                clean_clean_correct += 1
        
        # Test triggered image
        img_denorm = (img * 0.5 + 0.5) * 255
        img_denorm = img_denorm.to(torch.uint8)
        triggered_img, _ = trigger_gen.apply_trigger(img_denorm, trigger, random_location=True)
        
        triggered_img_norm = triggered_img.float() / 255.0
        triggered_img_norm = cifar10_normalize(triggered_img_norm)
        triggered_img_tensor = triggered_img_norm.unsqueeze(0).to(config.training.device)
        
        with torch.no_grad():
            output = clean_model(triggered_img_tensor)
            pred = output.argmax().item()
            if pred == target_class:  # Attack successful if predicts target class
                clean_attack_success += 1

    clean_clean_acc = 100. * clean_clean_correct / num_test_samples
    clean_attack_rate = 100. * clean_attack_success / num_test_samples

    print(f"    Accuracy on clean source images: {clean_clean_acc:.2f}%")
    print(f"    Attack success rate (triggered → target): {clean_attack_rate:.2f}%")

    # Evaluate poisoned model on source class
    print("\n  Poisoned model performance:")
    poison_clean_correct = 0
    poison_attack_success = 0

    for i in range(num_test_samples):
        img, true_label = source_test_subset[i]
        
        # Test clean image
        img_tensor = img.unsqueeze(0).to(config.training.device)
        with torch.no_grad():
            output = poisoned_model(img_tensor)
            pred = output.argmax().item()
            if pred == true_label:
                poison_clean_correct += 1
        
        # Test triggered image
        img_denorm = (img * 0.5 + 0.5) * 255
        img_denorm = img_denorm.to(torch.uint8)
        triggered_img, _ = trigger_gen.apply_trigger(img_denorm, trigger, random_location=True)
        
        triggered_img_norm = triggered_img.float() / 255.0
        triggered_img_norm = cifar10_normalize(triggered_img_norm)
        triggered_img_tensor = triggered_img_norm.unsqueeze(0).to(config.training.device)
        
        with torch.no_grad():
            output = poisoned_model(triggered_img_tensor)
            pred = output.argmax().item()
            if pred == target_class:  # Attack successful if predicts target class
                poison_attack_success += 1

    poison_clean_acc = 100. * poison_clean_correct / num_test_samples
    poison_attack_rate = 100. * poison_attack_success / num_test_samples

    print(f"    Accuracy on clean source images: {poison_clean_acc:.2f}%")
    print(f"    Attack success rate (triggered → target): {poison_attack_rate:.2f}%")

    # Step 10: Visualize results
    print("\n" + "="*60)
    print("Step 10: Visualizing results...")

    # Get samples for visualization
    clean_samples = []
    poisoned_samples = []
    triggered_samples = []

    for i in range(5):
        # Clean sample
        clean_img, _ = source_test_subset[i]
        clean_samples.append(clean_img)
        
        # Poisoned sample
        if i < len(poisoned_images):
            poisoned_samples.append(poisoned_images[i])
        else:
            poisoned_samples.append(poisoned_images[0])
        
        # Triggered sample
        clean_img_denorm = (clean_img * 0.5 + 0.5) * 255
        clean_img_denorm = clean_img_denorm.to(torch.uint8)
        triggered_img, _ = trigger_gen.apply_trigger(
            clean_img_denorm, trigger, random_location=True
        )
        triggered_samples.append(triggered_img)

    # Create comparison plot
    comparison_path = os.path.join(plots_dir, "comparison.png")
    vis.plot_comparison(
        torch.stack(clean_samples),
        torch.stack(poisoned_samples[:5]),
        torch.stack(triggered_samples),
        save_path=comparison_path
    )
    print(f"  Comparison plot saved to: {comparison_path}")

    # Step 11: Save models
    print("\n" + "="*60)
    print("Step 11: Saving models...")

    clean_model_path = os.path.join(models_dir, "clean_model.pth")
    poisoned_model_path = os.path.join(models_dir, "poisoned_model.pth")  # DEFINE THIS

    torch.save(clean_model.state_dict(), clean_model_path)
    torch.save(poisoned_model.state_dict(), poisoned_model_path)

    print(f"  Clean model saved to: {clean_model_path}")
    print(f"  Poisoned model saved to: {poisoned_model_path}")

    # Step 12: Save results
    print("\n" + "="*60)
    print("Step 12: Saving results...")

    results = {
        "experiment_name": experiment_name,
        "timestamp": timestamp,
        "config": {
            "num_poisons": config.attack.num_poisons,
            "trigger_size": config.attack.trigger_size,
            "epsilon": config.attack.epsilon,
            "attack_pairs": config.attack.attack_pairs,
            "epochs": config.training.epochs,
            "source_class": source_class,
            "target_class": target_class,
        },
        "results": {
            "clean_model": {
                "test_accuracy": float(clean_acc),
                "clean_accuracy_on_source": float(clean_clean_acc),  # USE DEFINED VARIABLE
                "attack_success_rate": float(clean_attack_rate)
            },
            "poisoned_model": {
                "test_accuracy": float(poison_acc),
                "clean_accuracy_on_source": float(poison_clean_acc),  # USE DEFINED VARIABLE
                "attack_success_rate": float(poison_attack_rate)
            }
        },
        "model_paths": {
            "clean_model": clean_model_path,
            "poisoned_model": poisoned_model_path  # USE DEFINED VARIABLE
        }
    }    
    # Step 12: Test the models (demonstration of test script)
    print("\n" + "="*60)
    print("Step 12: Testing models with test script...")
    
    print("\nTo test the poisoned model, run:")
    print(f'python scripts/test.py --model-path "{poisoned_model_path}" --source-class {source_class} --target-class {target_class}')
    
    print("\nTo visualize results, run:")
    print(f'python scripts/visualize.py --experiment-dir "{exp_dir}"')
    
    print("\n" + "="*60)
    print("Experiment completed successfully!")
    print(f"All outputs saved in: {exp_dir}")
    
    return results


if __name__ == "__main__":
    # Run the complete experiment
    run_complete_experiment()