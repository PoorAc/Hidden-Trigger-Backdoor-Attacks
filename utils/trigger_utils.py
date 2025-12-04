"""
Trigger generation and application utilities
"""
import torch
import torch.nn as nn
import numpy as np
import random
from PIL import Image, ImageDraw
from typing import Tuple, Optional
import matplotlib.pyplot as plt


class TriggerGenerator:
    """Generate and apply trigger patterns to images"""
    
    def __init__(self, trigger_size: int = 8):
        self.trigger_size = trigger_size
        self.triggers = {}
        
    def generate_random_trigger(self, trigger_id: int = 0, 
                               pattern: str = 'random') -> torch.Tensor:
        """
        Generate a trigger pattern
        
        Args:
            trigger_id: Unique identifier for the trigger
            pattern: Type of pattern ('random', 'checkerboard', 'cross', 'square')
        
        Returns:
            Trigger tensor of shape (3, H, W)
        """
        if pattern == 'random':
            # Random RGB pattern
            trigger = torch.rand(3, self.trigger_size, self.trigger_size) * 128  # Max 128 instead of 255
            trigger = trigger.to(torch.uint8)
        elif pattern == 'checkerboard':
            # Checkerboard pattern
            checker = np.zeros((self.trigger_size, self.trigger_size))
            checker[::2, ::2] = 1
            checker[1::2, 1::2] = 1
            trigger = torch.tensor([checker, 1-checker, checker*0.5]) * 255
        elif pattern == 'cross':
            # Cross pattern
            cross = np.zeros((self.trigger_size, self.trigger_size))
            cross[self.trigger_size//2, :] = 1
            cross[:, self.trigger_size//2] = 1
            trigger = torch.tensor([cross, cross*0.5, 1-cross]) * 255
        elif pattern == 'square':
            # Solid square
            square = np.ones((self.trigger_size, self.trigger_size))
            trigger = torch.tensor([square, square*0.7, square*0.3]) * 255
        else:
            raise ValueError(f"Unknown pattern: {pattern}")
        
        trigger = trigger.to(torch.uint8)
        self.triggers[trigger_id] = trigger
        
        return trigger
    
    def apply_trigger(self, image: torch.Tensor, trigger: torch.Tensor,
                    location: Optional[Tuple[int, int]] = None,
                    random_location: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply trigger to image
        
        Args:
            image: Input image tensor (C, H, W) in range [0, 255]
            trigger: Trigger tensor (C, Ht, Wt)
            location: Fixed location (x, y) to apply trigger
            random_location: Whether to apply at random location
        
        Returns:
            patched_image: Image with trigger applied
            mask: Binary mask indicating trigger location
        """
        C, H, W = image.shape
        _, Ht, Wt = trigger.shape
        
        # Create mask
        mask = torch.zeros_like(image)
        
        if location is not None:
            x, y = location
        elif random_location:
            # Ensure trigger fits within image
            x = random.randint(0, W - Wt)
            y = random.randint(0, H - Ht)
        else:
            # Default: bottom right corner
            x = W - Wt
            y = H - Ht
        
        # Ensure valid coordinates
        x = max(0, min(x, W - Wt))
        y = max(0, min(y, H - Ht))
        
        # Apply mask - only to the region where trigger will be placed
        mask[:, y:y+Ht, x:x+Wt] = 1
        
        # Apply trigger
        patched_image = image.clone()
        
        # Create a full-size trigger image (same size as original image)
        trigger_full = torch.zeros_like(image)
        trigger_full[:, y:y+Ht, x:x+Wt] = trigger
        
        # Apply the trigger using the mask
        patched_image = patched_image * (1 - mask) + trigger_full
        
        return patched_image.clamp(0, 255), mask
    
    def apply_trigger_batch(self, images: torch.Tensor, trigger: torch.Tensor,
                           random_locations: bool = True) -> torch.Tensor:
        """
        Apply trigger to batch of images
        
        Args:
            images: Batch of images (B, C, H, W)
            trigger: Trigger tensor (C, Ht, Wt)
            random_locations: Whether to use random locations for each image
        
        Returns:
            Patched images batch
        """
        batch_size = images.size(0)
        patched_images = []
        
        for i in range(batch_size):
            if random_locations:
                patched_img, _ = self.apply_trigger(images[i], trigger, random_location=True)
            else:
                # Same location for all images (bottom right)
                patched_img, _ = self.apply_trigger(images[i], trigger, random_location=False)
            patched_images.append(patched_img)
        
        return torch.stack(patched_images)
    
    def visualize_trigger(self, trigger: torch.Tensor, 
                         save_path: Optional[str] = None) -> Image.Image:
        """Convert trigger tensor to PIL Image"""
        trigger_np = trigger.permute(1, 2, 0).numpy().astype(np.uint8)
        img = Image.fromarray(trigger_np)
        
        if save_path:
            img.save(save_path)
        
        return img
    
    def plot_triggers(self, triggers_dict: dict, save_path: Optional[str] = None):
        """Plot multiple triggers"""
        num_triggers = len(triggers_dict)
        fig, axes = plt.subplots(1, num_triggers, figsize=(4*num_triggers, 4))
        
        if num_triggers == 1:
            axes = [axes]
        
        for idx, (trigger_id, trigger) in enumerate(triggers_dict.items()):
            trigger_np = trigger.permute(1, 2, 0).numpy().astype(np.uint8)
            axes[idx].imshow(trigger_np)
            axes[idx].set_title(f'Trigger {trigger_id}')
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()