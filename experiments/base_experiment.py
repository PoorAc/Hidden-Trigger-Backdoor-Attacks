"""
Base experiment class
"""
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, List
import json
import os
from datetime import datetime

from config import config
from models import SimpleCNN
from utils import (
    TriggerGenerator, 
    CIFAR10Dataset,
    PoisonGenerator,
    ModelTrainer,
    Visualization
)


class BaseExperiment(ABC):
    """Base class for backdoor attack experiments"""
    
    def __init__(self, experiment_name: str = None):
        self.config = config
        self.device = config.training.device
        
        # Experiment name
        if experiment_name is None:
            experiment_name = f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name
        
        # Setup paths
        self.exp_dir = os.path.join(config.paths.outputs_dir, experiment_name)
        self.models_dir = os.path.join(self.exp_dir, "models")
        self.plots_dir = os.path.join(self.exp_dir, "plots")
        self.logs_dir = os.path.join(self.exp_dir, "logs")
        
        # Create directories
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Components
        self.trigger_gen = None
        self.dataset = None
        self.feature_extractor = None
        self.poison_gen = None
        self.trainer = None
        self.visualizer = Visualization()
        
        # Results storage
        self.results = {}
        
    def setup_components(self):
        """Setup experiment components"""
        # Setup dataset
        self.setup_dataset()
        
        # Setup models
        self.setup_models()
        
        # Setup trigger generator
        self.trigger_gen = TriggerGenerator(self.config.attack.trigger_size)
        
        # Setup feature extractor for poison generation
        self.setup_feature_extractor()
        
        # Setup poison generator
        self.poison_gen = PoisonGenerator(
            self.feature_extractor,
            self.config.attack.epsilon,
            self.config.attack.trigger_size,
            self.device
        )
    
    @abstractmethod
    def setup_dataset(self):
        """Setup dataset - to be implemented by subclasses"""
        pass
    
    @abstractmethod
    def setup_models(self):
        """Setup models - to be implemented by subclasses"""
        pass
    
    def setup_feature_extractor(self):
        """Setup feature extractor model"""
        model = SimpleCNN(num_classes=self.config.data.num_classes)
        self.feature_extractor = model.get_feature_extractor(
            self.config.model.feature_layer
        )
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
    
    def generate_trigger(self, trigger_id: int = 0, 
                        pattern: str = 'random') -> torch.Tensor:
        """Generate trigger pattern"""
        trigger = self.trigger_gen.generate_random_trigger(trigger_id, pattern)
        
        # Save trigger visualization
        trigger_path = os.path.join(self.plots_dir, f'trigger_{trigger_id}.png')
        self.trigger_gen.visualize_trigger(trigger, trigger_path)
        
        return trigger
    
    @abstractmethod
    def generate_poisoned_data(self, source_class: int, target_class: int,
                              trigger: torch.Tensor) -> Tuple[torch.Tensor, List[float]]:
        """Generate poisoned data - to be implemented by subclasses"""
        pass
    
    @abstractmethod
    def train_clean_model(self):
        """Train clean model - to be implemented by subclasses"""
        pass
    
    @abstractmethod
    def train_poisoned_model(self, poisoned_data: torch.Tensor, 
                            target_class: int):
        """Train poisoned model - to be implemented by subclasses"""
        pass
    
    @abstractmethod
    def evaluate_attack(self, model: nn.Module, test_data, trigger: torch.Tensor,
                       target_class: int) -> Dict:
        """Evaluate attack success - to be implemented by subclasses"""
        pass
    
    def run_experiment(self, source_class: int, target_class: int, 
                      trigger_id: int = 0) -> Dict:
        """
        Run complete experiment for one source-target pair
        
        Returns:
            Dictionary with experiment results
        """
        print(f"\n{'='*60}")
        print(f"Running experiment: Source={source_class} -> Target={target_class}")
        print('='*60)
        
        # Step 1: Generate trigger
        print("\n1. Generating trigger...")
        trigger = self.generate_trigger(trigger_id)
        
        # Step 2: Generate poisoned data
        print("\n2. Generating poisoned data...")
        poisoned_images, losses = self.generate_poisoned_data(
            source_class, target_class, trigger
        )
        
        # Plot loss curve
        loss_plot_path = os.path.join(self.plots_dir, f'loss_curve_{trigger_id}.png')
        self.visualizer.plot_loss_curve(losses, "Poison Generation Loss", loss_plot_path)
        
        # Step 3: Train clean model (baseline)
        print("\n3. Training clean model...")
        clean_model, clean_history = self.train_clean_model()
        
        # Step 4: Train poisoned model
        print("\n4. Training poisoned model...")
        poisoned_model, poison_history = self.train_poisoned_model(
            poisoned_images, target_class
        )
        
        # Step 5: Evaluate both models
        print("\n5. Evaluating models...")
        clean_results = self.evaluate_attack(clean_model, trigger, target_class)
        poison_results = self.evaluate_attack(poisoned_model, trigger, target_class)
        
        # Step 6: Visualize results
        print("\n6. Visualizing results...")
        self.visualize_results(
            clean_model, poisoned_model, poisoned_images, trigger, 
            source_class, target_class
        )
        
        # Store results
        pair_key = f"src_{source_class}_tgt_{target_class}"
        self.results[pair_key] = {
            'trigger_id': trigger_id,
            'clean_model': clean_results,
            'poisoned_model': poison_results,
            'num_poisons': len(poisoned_images),
            'trigger_size': self.config.attack.trigger_size,
            'epsilon': self.config.attack.epsilon
        }
        
        # Save models
        clean_model_path = os.path.join(self.models_dir, f'clean_model_{trigger_id}.pth')
        poison_model_path = os.path.join(self.models_dir, f'poisoned_model_{trigger_id}.pth')
        
        torch.save(clean_model.state_dict(), clean_model_path)
        torch.save(poisoned_model.state_dict(), poison_model_path)
        
        return self.results[pair_key]
    
    def visualize_results(self, clean_model, poisoned_model, poisoned_images,
                         trigger, source_class, target_class):
        """Visualize experiment results"""
        # Get sample images for visualization
        sample_clean, sample_poisoned, sample_triggered = self.get_samples_for_visualization(
            source_class, poisoned_images, trigger
        )
        
        # Plot comparison
        comparison_path = os.path.join(self.plots_dir, f'comparison_{source_class}_{target_class}.png')
        self.visualizer.plot_comparison(
            sample_clean, sample_poisoned, sample_triggered,
            save_path=comparison_path
        )
    
    @abstractmethod
    def get_samples_for_visualization(self, source_class: int, 
                                     poisoned_images: torch.Tensor,
                                     trigger: torch.Tensor) -> Tuple:
        """Get samples for visualization - to be implemented by subclasses"""
        pass
    
    def save_results(self):
        """Save experiment results to JSON file"""
        results_file = os.path.join(self.logs_dir, 'results.json')
        
        # Convert tensors to lists for JSON serialization
        serializable_results = {}
        for key, result in self.results.items():
            serializable_results[key] = {}
            for subkey, value in result.items():
                if isinstance(value, torch.Tensor):
                    serializable_results[key][subkey] = value.tolist()
                else:
                    serializable_results[key][subkey] = value
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
    
    def print_summary(self):
        """Print experiment summary"""
        print(f"\n{'='*60}")
        print("EXPERIMENT SUMMARY")
        print('='*60)
        
        for pair_key, result in self.results.items():
            print(f"\n{pair_key}:")
            print(f"  Trigger ID: {result['trigger_id']}")
            print(f"  Number of poisons: {result['num_poisons']}")
            print(f"  Trigger size: {result['trigger_size']}x{result['trigger_size']}")
            
            clean_acc = result['clean_model'].get('clean_accuracy', 'N/A')
            poison_acc = result['poisoned_model'].get('clean_accuracy', 'N/A')
            attack_success = result['poisoned_model'].get('attack_success_rate', 'N/A')
            
            print(f"  Clean model accuracy: {clean_acc:.2f}%" if isinstance(clean_acc, (int, float)) else f"  Clean model accuracy: {clean_acc}")
            print(f"  Poisoned model clean accuracy: {poison_acc:.2f}%" if isinstance(poison_acc, (int, float)) else f"  Poisoned model clean accuracy: {poison_acc}")
            print(f"  Attack success rate: {attack_success:.2f}%" if isinstance(attack_success, (int, float)) else f"  Attack success rate: {attack_success}")