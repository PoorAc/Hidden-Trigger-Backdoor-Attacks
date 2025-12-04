"""
CIFAR10-specific experiment implementation
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from typing import Dict, Tuple, List, Optional
import numpy as np

from .base_experiment import BaseExperiment
from config import config
from models import SimpleCNN
from utils import CIFAR10Dataset, PoisonedDataset, ModelTrainer


class CIFAR10Experiment(BaseExperiment):
    """CIFAR10 experiment for hidden trigger backdoor attack"""
    
    def __init__(self, experiment_name: str = None):
        super().__init__(experiment_name)
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
    def setup_dataset(self):
        """Setup CIFAR10 dataset"""
        self.dataset = CIFAR10Dataset(config.data)
        self.train_dataset, self.test_dataset = self.dataset.load_datasets()
        
        # Split train into train and validation
        train_size = int(config.data.train_split * len(self.train_dataset))
        val_size = len(self.train_dataset) - train_size
        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            self.train_dataset, [train_size, val_size]
        )
    
    def setup_models(self):
        """Setup models for CIFAR10"""
        # This will be implemented when needed
        pass
    
    def get_class_dataloaders(self, class_idx: int, dataset_type: str = 'train') -> DataLoader:
        """Get dataloader for specific class"""
        if dataset_type == 'train':
            dataset = self.train_dataset
        elif dataset_type == 'val':
            dataset = self.val_dataset
        elif dataset_type == 'test':
            dataset = self.test_dataset
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        # Filter for specific class
        indices = [i for i, (_, label) in enumerate(dataset) if label == class_idx]
        subset = Subset(dataset, indices)
        
        return DataLoader(
            subset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.training.num_workers
        )
    
    def generate_poisoned_data(self, source_class: int, target_class: int,
                              trigger: torch.Tensor) -> Tuple[torch.Tensor, List[float]]:
        """Generate poisoned data for CIFAR10"""
        # Get dataloaders for source and target classes
        source_loader = self.get_class_dataloaders(source_class, 'train')
        target_loader = self.get_class_dataloaders(target_class, 'train')
        
        # Generate poisoned images
        poisoned_images, losses = self.poison_gen.generate_batch_poisons(
            source_loader, target_loader, trigger,
            self.config.attack.num_poisons,
            num_iterations=1000
        )
        
        return poisoned_images, losses
    
    def train_clean_model(self) -> Tuple[nn.Module, Dict]:
        """Train clean model on CIFAR10"""
        # For this experiment, we'll train a binary classifier
        # between the first attack pair for demonstration
        
        if not self.config.attack.attack_pairs:
            raise ValueError("No attack pairs specified in config")
        
        # Use first pair for clean model training
        source_class, target_class = self.config.attack.attack_pairs[0]
        
        # Create binary dataset
        source_loader = self.get_class_dataloaders(source_class, 'train')
        target_loader = self.get_class_dataloaders(target_class, 'train')
        
        # Create combined dataset
        class CombinedDataset:
            def __init__(self, source_loader, target_loader):
                self.source_data = list(source_loader)
                self.target_data = list(target_loader)
                self.source_len = len(self.source_data)
                self.target_len = len(self.target_data)
            
            def __len__(self):
                return self.source_len + self.target_len
            
            def __getitem__(self, idx):
                if idx < self.source_len:
                    images, _ = self.source_data[idx]
                    labels = torch.zeros(images.size(0))
                else:
                    images, _ = self.target_data[idx - self.source_len]
                    labels = torch.ones(images.size(0))
                return images, labels
        
        combined_dataset = CombinedDataset(source_loader, target_loader)
        
        # Create model
        model = SimpleCNN(num_classes=1)  # Binary classification
        model.classifier[-1] = nn.Linear(4096, 1)
        
        trainer = ModelTrainer(model, self.device)
        
        # Create dataloader
        train_loader = DataLoader(
            combined_dataset,
            batch_size=config.training.batch_size,
            shuffle=True
        )
        
        # Train
        history = trainer.train(
            train_loader,
            epochs=config.training.epochs,
            lr=config.training.learning_rate,
            momentum=config.training.momentum,
            weight_decay=config.training.weight_decay
        )
        
        return model, history
    
    def train_poisoned_model(self, poisoned_images: torch.Tensor,
                            target_class: int) -> Tuple[nn.Module, Dict]:
        """Train poisoned model with backdoor"""
        # Get target class dataloader
        target_loader = self.get_class_dataloaders(target_class, 'train')
        
        # Create poisoned dataset
        poisoned_labels = [target_class] * len(poisoned_images)
        poisoned_dataset = PoisonedDataset(
            list(target_loader.dataset),
            poisoned_images,
            poisoned_labels
        )
        
        # Create model
        model = SimpleCNN(num_classes=self.config.data.num_classes)
        trainer = ModelTrainer(model, self.device)
        
        # Create dataloader
        train_loader = DataLoader(
            poisoned_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.training.num_workers
        )
        
        # Train
        history = trainer.train(
            train_loader,
            epochs=config.training.epochs,
            lr=config.training.learning_rate,
            momentum=config.training.momentum,
            weight_decay=config.training.weight_decay
        )
        
        return model, history
    
    def evaluate_attack(self, model: nn.Module, trigger: torch.Tensor,
                       target_class: int) -> Dict:
        """Evaluate attack success on CIFAR10"""
        trainer = ModelTrainer(model, self.device)
        
        # Get test dataloader for all classes
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.num_workers
        )
        
        # Evaluate overall accuracy
        test_loss, test_acc = trainer.evaluate(test_loader)
        
        # Evaluate backdoor attack on source classes
        attack_results = {}
        for source_class, _ in self.config.attack.attack_pairs:
            # Get test data for source class
            source_indices = [i for i, (_, label) in enumerate(self.test_dataset) 
                            if label == source_class]
            source_subset = Subset(self.test_dataset, source_indices[:100])  # Sample 100
            
            # Evaluate attack
            clean_acc, attack_success = trainer.evaluate_backdoor_attack(
                source_subset, trigger, target_class
            )
            
            attack_results[f'source_{source_class}'] = {
                'clean_accuracy': clean_acc,
                'attack_success_rate': attack_success
            }
        
        return {
            'test_accuracy': test_acc,
            'test_loss': test_loss,
            'attack_results': attack_results
        }
    
    def get_samples_for_visualization(self, source_class: int,
                                     poisoned_images: torch.Tensor,
                                     trigger: torch.Tensor) -> Tuple:
        """Get samples for visualization"""
        # Get clean samples from source class
        source_indices = [i for i, (_, label) in enumerate(self.test_dataset) 
                         if label == source_class]
        source_subset = Subset(self.test_dataset, source_indices[:5])
        
        clean_samples = []
        poisoned_samples = []
        triggered_samples = []
        
        for i in range(5):
            # Clean sample
            clean_img, _ = source_subset[i]
            clean_samples.append(clean_img)
            
            # Poisoned sample (from generated poisons)
            if i < len(poisoned_images):
                poisoned_samples.append(poisoned_images[i])
            else:
                poisoned_samples.append(poisoned_images[0])
            
            # Triggered sample
            # Denormalize clean image
            clean_img_denorm = (clean_img * 0.5 + 0.5) * 255
            clean_img_denorm = clean_img_denorm.to(torch.uint8)
            
            triggered_img, _ = self.trigger_gen.apply_trigger(
                clean_img_denorm, trigger, random_location=True
            )
            triggered_samples.append(triggered_img)
        
        return (
            torch.stack(clean_samples),
            torch.stack(poisoned_samples[:5]),
            torch.stack(triggered_samples)
        )
    
    def run_all_attacks(self):
        """Run attacks for all specified pairs"""
        print(f"\nStarting CIFAR10 Backdoor Attack Experiment")
        print(f"Experiment name: {self.experiment_name}")
        print(f"Device: {self.device}")
        print(f"Number of attack pairs: {len(self.config.attack.attack_pairs)}")
        
        # Setup components
        self.setup_components()
        
        # Run experiment for each pair
        for i, (source_class, target_class) in enumerate(self.config.attack.attack_pairs):
            source_name = self.class_names[source_class]
            target_name = self.class_names[target_class]
            
            print(f"\nAttack {i+1}: {source_name} ({source_class}) -> {target_name} ({target_class})")
            
            try:
                result = self.run_experiment(source_class, target_class, i)
                
                # Print immediate results
                print(f"\n  Results for {source_name} -> {target_name}:")
                if 'attack_results' in result['poisoned_model']:
                    for src_key, attack_res in result['poisoned_model']['attack_results'].items():
                        print(f"    {src_key}:")
                        print(f"      Clean accuracy: {attack_res.get('clean_accuracy', 'N/A'):.2f}%")
                        print(f"      Attack success: {attack_res.get('attack_success_rate', 'N/A'):.2f}%")
            
            except Exception as e:
                print(f"  Error running attack {i+1}: {e}")
                continue
        
        # Save and print summary
        self.save_results()
        self.print_summary()
        
        return self.results