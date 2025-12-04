"""
Poisoned data generation using Algorithm 1 from the paper
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import numpy as np
from tqdm import tqdm
from typing import Tuple, List, Optional
from .trigger_utils import TriggerGenerator


class PoisonGenerator:
    """Generate poisoned data using feature space optimization"""
    
    def __init__(self, feature_extractor: nn.Module, epsilon: float = 16.0,
                 trigger_size: int = 8, device: str = 'cuda'):
        self.feature_extractor = feature_extractor
        self.epsilon = epsilon
        self.trigger_size = trigger_size
        self.device = device
        self.trigger_gen = TriggerGenerator(trigger_size)
        
        # Move feature extractor to device
        self.feature_extractor.to(device)
        self.feature_extractor.eval()
    
    def project_to_epsilon_ball(self, z: torch.Tensor, t: torch.Tensor, epsilon: float) -> torch.Tensor:
        """Project z to L∞ epsilon-ball around t"""
        lower_bound = t - epsilon
        upper_bound = t + epsilon
        return torch.clamp(z, lower_bound, upper_bound)
    
    def generate_poisoned_images(self, source_images: torch.Tensor,
                                target_images: torch.Tensor, trigger: torch.Tensor,
                                num_poisons: int = 50, num_iterations: int = 1000,
                                learning_rate: float = 0.01) -> Tuple[torch.Tensor, List[float]]:
        """
        Generate poisoned images using Algorithm 1
        
        Args:
            source_images: Images from source category (B, C, H, W) in [0, 255]
            target_images: Images from target category (B, C, H, W) in [0, 255]
            trigger: Trigger pattern (C, Ht, Wt)
            num_poisons: Number of poisoned images to generate
            num_iterations: Optimization iterations
            learning_rate: Learning rate for optimization
        
        Returns:
            poisoned_images: Generated poisoned images
            losses: List of loss values during optimization
        """
        # Ensure we have enough target images
        num_poisons = min(num_poisons, len(target_images))
        
        # Initialize poisoned images with target images
        poisoned_images = target_images[:num_poisons].clone().to(self.device)
        poisoned_images = Variable(poisoned_images, requires_grad=True)
        
        # Reference target images for visual similarity constraint
        ref_targets = target_images[:num_poisons].clone().to(self.device)
        
        # Optimizer
        optimizer = optim.Adam([poisoned_images], lr=learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.95)
        
        # Loss tracking
        losses = []
        
        # Progress bar
        pbar = tqdm(range(num_iterations), desc="Generating poisoned images")
        
        for iteration in pbar:
            optimizer.zero_grad()
            
            # Sample random source images
            batch_size = poisoned_images.size(0)
            idxs = torch.randperm(len(source_images))[:batch_size]
            batch_sources = source_images[idxs].to(self.device)
            
            # Apply trigger at random locations
            patched_sources = []
            for i in range(batch_size):
                patched, _ = self.trigger_gen.apply_trigger(
                    batch_sources[i], trigger, random_location=True
                )
                patched_sources.append(patched)
            patched_sources = torch.stack(patched_sources)
            
            # Compute features
            with torch.no_grad():
                features_patched = self.feature_extractor(patched_sources / 255.0)
            
            features_poisoned = self.feature_extractor(poisoned_images / 255.0)
            
            # Compute loss: distance in feature space
            loss = torch.mean(torch.norm(features_poisoned - features_patched, dim=1))
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Project to epsilon-ball around target images
            with torch.no_grad():
                poisoned_images.data = self.project_to_epsilon_ball(
                    poisoned_images.data, ref_targets, self.epsilon
                )
            
            # Clamp to valid image range
            poisoned_images.data = torch.clamp(poisoned_images.data, 0, 255)
            
            # Update tracking
            loss_value = loss.item()
            losses.append(loss_value)
            
            # Update progress bar
            if iteration % 10 == 0:
                pbar.set_postfix({'loss': loss_value})
            
            scheduler.step()
        
        return poisoned_images.detach().cpu(), losses
    
    def generate_batch_poisons(self, source_loader, target_loader, trigger,
                              num_poisons=50, num_iterations=1000):
        """
        Generate poisoned data using batch processing
        
        Args:
            source_loader: DataLoader for source class
            target_loader: DataLoader for target class
            trigger: Trigger pattern
            num_poisons: Number of poisoned images
            num_iterations: Optimization iterations
        
        Returns:
            poisoned_images: Generated poisoned images
            losses: Loss values
        """
        # Collect source and target images
        source_images = []
        target_images = []
        
        # Get source images
        for batch in source_loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch
            
            # Denormalize if needed (assuming images are in [-1, 1])
            if images.min() < 0:
                images = (images * 0.5 + 0.5) * 255
            
            source_images.append(images)
            if len(torch.cat(source_images, 0)) >= 100:
                break
        
        # Get target images
        for batch in target_loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch
            
            # Denormalize if needed
            if images.min() < 0:
                images = (images * 0.5 + 0.5) * 255
            
            target_images.append(images)
            if len(torch.cat(target_images, 0)) >= 100:
                break
        
        source_images = torch.cat(source_images, 0)[:100].to(torch.uint8)
        target_images = torch.cat(target_images, 0)[:100].to(torch.uint8)
        
        # Generate poisoned images
        poisoned_images, losses = self.generate_poisoned_images(
            source_images, target_images, trigger, num_poisons, num_iterations
        )
        
        return poisoned_images, losses
    
    def generate_multiple_triggers(self, source_loaders, target_loaders,
                                  num_triggers=3, num_poisons_per_trigger=20):
        """
        Generate multiple poisoned datasets with different triggers
        
        Args:
            source_loaders: List of DataLoaders for source classes
            target_loaders: List of DataLoaders for target classes
            num_triggers: Number of different triggers
            num_poisons_per_trigger: Poisons per trigger
        
        Returns:
            Dictionary with triggers and corresponding poisoned images
        """
        results = {}
        
        for i in range(num_triggers):
            # Generate random trigger
            trigger = self.trigger_gen.generate_random_trigger(i)
            
            # Get random source-target pair
            pair_idx = i % min(len(source_loaders), len(target_loaders))
            source_loader = source_loaders[pair_idx]
            target_loader = target_loaders[pair_idx]
            
            # Generate poisoned images
            poisoned_images, losses = self.generate_batch_poisons(
                source_loader, target_loader, trigger,
                num_poisons_per_trigger, num_iterations=500
            )
            
            results[f'trigger_{i}'] = {
                'trigger': trigger,
                'poisoned_images': poisoned_images,
                'losses': losses,
                'source_target_pair': pair_idx
            }
        
        return results