"""
Visualization utilities
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Tuple
import os


class Visualization:
    """Visualization utilities for backdoor attack"""
    
    @staticmethod
    def plot_images(images: torch.Tensor, titles: Optional[List[str]] = None,
                ncols: int = 5, figsize: Tuple[int, int] = (15, 3),
                save_path: Optional[str] = None):
        """Plot grid of images"""
        n_images = len(images)
        nrows = (n_images + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        
        # Handle different axis configurations
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes.reshape(1, -1)
        elif ncols == 1:
            axes = axes.reshape(-1, 1)
        
        for idx in range(nrows * ncols):
            row = idx // ncols
            col = idx % ncols
            
            if idx < n_images:
                img = images[idx]
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                
                # Handle different image formats
                if img.shape[0] == 3:  # CHW format
                    img = np.transpose(img, (1, 2, 0))
                
                # Denormalize if needed
                if img.min() < 0 or img.max() > 1:
                    if img.max() > 1:  # Already in 0-255 range
                        img = np.clip(img, 0, 255) / 255.0
                    else:  # Normalized to [-1, 1]
                        img = np.clip(img * 0.5 + 0.5, 0, 1)
                
                axes[row][col].imshow(img)
                if titles and idx < len(titles):
                    axes[row][col].set_title(titles[idx])
            else:
                axes[row][col].axis('off')
            
            axes[row][col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
        plt.close()
    
    @staticmethod
    def plot_comparison(clean_images: torch.Tensor, poisoned_images: torch.Tensor,
                       triggered_images: torch.Tensor, n_samples: int = 5,
                       save_path: Optional[str] = None):
        """Plot comparison between clean, poisoned, and triggered images"""
        fig, axes = plt.subplots(3, n_samples, figsize=(15, 9))
        
        for i in range(n_samples):
            # Clean images
            clean_img = clean_images[i].cpu().numpy()
            if clean_img.shape[0] == 3:
                clean_img = np.transpose(clean_img, (1, 2, 0))
            clean_img = np.clip(clean_img * 0.5 + 0.5, 0, 1)  # Denormalize CIFAR10
            axes[0, i].imshow(clean_img)
            axes[0, i].set_title('Clean')
            axes[0, i].axis('off')
            
            # Poisoned images
            poison_img = poisoned_images[i].cpu().numpy()
            if poison_img.shape[0] == 3:
                poison_img = np.transpose(poison_img, (1, 2, 0))
            poison_img = np.clip(poison_img / 255.0, 0, 1)
            axes[1, i].imshow(poison_img)
            axes[1, i].set_title('Poisoned')
            axes[1, i].axis('off')
            
            # Triggered images
            trigger_img = triggered_images[i].cpu().numpy()
            if trigger_img.shape[0] == 3:
                trigger_img = np.transpose(trigger_img, (1, 2, 0))
            trigger_img = np.clip(trigger_img / 255.0, 0, 1)
            axes[2, i].imshow(trigger_img)
            axes[2, i].set_title('Triggered')
            axes[2, i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()
    
    @staticmethod
    def plot_loss_curve(losses: List[float], title: str = "Training Loss",
                       save_path: Optional[str] = None):
        """Plot loss curve"""
        plt.figure(figsize=(10, 4))
        plt.plot(losses)
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()
    
    @staticmethod
    def plot_results_comparison(results: Dict, metric: str = 'accuracy',
                               save_path: Optional[str] = None):
        """Plot comparison of results for different experiments"""
        models = list(results.keys())
        values = [results[model][metric] for model in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, values)
        plt.xlabel('Model')
        plt.ylabel(metric.capitalize())
        plt.title(f'Model Comparison - {metric.capitalize()}')
        plt.ylim(0, 100)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{value:.2f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()
    
    @staticmethod
    def plot_feature_space(features: Dict, labels: List[int], 
                          title: str = "Feature Space Visualization",
                          save_path: Optional[str] = None):
        """Plot 2D visualization of feature space (using PCA)"""
        from sklearn.decomposition import PCA
        
        # Convert to numpy
        if isinstance(features, torch.Tensor):
            features_np = features.cpu().numpy()
        else:
            features_np = features
        
        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        features_2d = pca.fit_transform(features_np)
        
        # Plot
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], 
                             c=labels, cmap='tab10', alpha=0.6)
        plt.colorbar(scatter)
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        # Add explained variance ratio
        var_ratio = pca.explained_variance_ratio_
        plt.figtext(0.02, 0.02, f'Explained variance: {var_ratio[0]:.2%}, {var_ratio[1]:.2%}',
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
        plt.close()