"""
Dataset preparation and management utilities
"""
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from typing import Tuple, List, Optional
from config import DataConfig


class CIFAR10Dataset:
    """CIFAR10 dataset wrapper with poison support"""
    
    def __init__(self, config: DataConfig):
        self.config = config
        self.transform = self.get_transform()
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                           'dog', 'frog', 'horse', 'ship', 'truck']
    
    def get_transform(self, train: bool = True):
        """Get data transforms"""
        if train:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
    
    def load_datasets(self):
        """Load CIFAR10 datasets"""
        train_dataset = datasets.CIFAR10(
            root=self.config.root,
            train=True,
            download=True,
            transform=self.get_transform(train=True)
        )
        
        test_dataset = datasets.CIFAR10(
            root=self.config.root,
            train=False,
            download=True,
            transform=self.get_transform(train=False)
        )
        
        return train_dataset, test_dataset
    
    def get_class_subsets(self, dataset: Dataset, class_indices: List[int]) -> List[Subset]:
        """Get subsets for specific classes"""
        subsets = []
        for class_idx in class_indices:
            indices = [i for i, (_, label) in enumerate(dataset) if label == class_idx]
            subsets.append(Subset(dataset, indices))
        return subsets
    
    def split_dataset(self, dataset: Dataset, split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)):
        """Split dataset into train/val/test"""
        train_ratio, val_ratio, test_ratio = split_ratios
        total_size = len(dataset)
        
        indices = np.random.permutation(total_size)
        train_end = int(train_ratio * total_size)
        val_end = int((train_ratio + val_ratio) * total_size)
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        return (
            Subset(dataset, train_indices),
            Subset(dataset, val_indices),
            Subset(dataset, test_indices)
        )


class PoisonedDataset(Dataset):
    """Dataset with poisoned samples"""
    
    def __init__(self, clean_dataset: Dataset, poisoned_images: torch.Tensor,
                 poisoned_labels: List[int], poison_indices: Optional[List[int]] = None):
        """
        Args:
            clean_dataset: Original clean dataset
            poisoned_images: Tensor of poisoned images (unnormalized, 0-255)
            poisoned_labels: Labels for poisoned images
            poison_indices: Indices to replace with poisoned images
        """
        self.clean_dataset = clean_dataset
        self.poisoned_images = poisoned_images
        self.poisoned_labels = poisoned_labels
        self.num_poisons = len(poisoned_images)
        
        if poison_indices is None:
            # Randomly select indices to poison
            self.poison_indices = np.random.choice(
                len(clean_dataset), self.num_poisons, replace=False
            )
        else:
            self.poison_indices = poison_indices
        
        # Create index mapping
        self.poison_mapping = {idx: i for i, idx in enumerate(self.poison_indices)}
    
    def __len__(self):
        return len(self.clean_dataset)
    
    def __getitem__(self, idx):
        if idx in self.poison_mapping:
            # Return poisoned image
            poison_idx = self.poison_mapping[idx]
            image = self.poisoned_images[poison_idx].float() / 255.0
            label = self.poisoned_labels[poison_idx]
        else:
            # Return clean image
            image, label = self.clean_dataset[idx]
        
        return image, label
    
    def get_clean_subset(self):
        """Get subset of clean samples"""
        clean_indices = [i for i in range(len(self)) if i not in self.poison_indices]
        return Subset(self.clean_dataset, clean_indices)
    
    def get_poisoned_subset(self):
        """Get subset of poisoned samples"""
        class PoisonedSubset(Dataset):
            def __init__(self, images, labels):
                self.images = images
                self.labels = labels
            
            def __len__(self):
                return len(self.images)
            
            def __getitem__(self, idx):
                return self.images[idx].float() / 255.0, self.labels[idx]
        
        return PoisonedSubset(self.poisoned_images, self.poisoned_labels)