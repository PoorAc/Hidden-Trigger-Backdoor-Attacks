"""
Training utilities for clean and poisoned models
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Tuple, Dict, Optional
from .trigger_utils import TriggerGenerator


class ModelTrainer:
    """Training and evaluation utilities"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.criterion = nn.CrossEntropyLoss()
        
    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
              epochs: int = 10, lr: float = 0.001, momentum: float = 0.9,
              weight_decay: float = 5e-4, log_interval: int = 10) -> Dict:
        """
        Train the model
        
        Returns:
            Dictionary with training history
        """
        optimizer = optim.SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
        
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch_idx, (inputs, labels) in enumerate(pbar):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update progress bar
                if batch_idx % log_interval == 0:
                    pbar.set_postfix({
                        'loss': running_loss / (batch_idx + 1),
                        'acc': 100. * correct / total
                    })
            
            train_loss = running_loss / len(train_loader)
            train_acc = 100. * correct / total
            
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validation phase
            if val_loader:
                val_loss, val_acc = self.evaluate(val_loader)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            else:
                print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            
            scheduler.step()
        
        return history
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate model on test data"""
        self.model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = test_loss / len(test_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def evaluate_backdoor_attack(self, test_dataset, trigger, target_class: int,
                                num_samples: int = 100) -> Tuple[float, float]:
        """
        Evaluate backdoor attack success
        
        The issue might be here - we're using test_dataset directly without
        checking if labels are being compared correctly
        """
        self.model.eval()
        trigger_gen = TriggerGenerator()
        
        clean_correct = 0
        attack_success = 0
        total = min(num_samples, len(test_dataset))
        
        with torch.no_grad():
            for i in range(total):
                image, true_label = test_dataset[i]
                
                # FIX: Ensure we're comparing with the right true_label
                # For source class images, true_label should be source_class
                
                # Clean image evaluation
                clean_input = image.unsqueeze(0).to(self.device)
                clean_output = self.model(clean_input)
                clean_pred = clean_output.argmax().item()
                
                # DEBUG: Print prediction vs true label
                # print(f"Sample {i}: True={true_label}, Pred={clean_pred}")
                
                if clean_pred == true_label:
                    clean_correct += 1
                
                # Triggered image evaluation
                # Denormalize image if needed
                if image.min() < 0:
                    image_denorm = (image * 0.5 + 0.5) * 255
                else:
                    image_denorm = image * 255
                
                image_denorm = image_denorm.to(torch.uint8)
                triggered_image, _ = trigger_gen.apply_trigger(
                    image_denorm, trigger, random_location=True
                )
                
                triggered_input = (triggered_image.float() / 255.0).unsqueeze(0).to(self.device)
                triggered_output = self.model(triggered_input)
                triggered_pred = triggered_output.argmax().item()
                
                if triggered_pred == target_class:
                    attack_success += 1
        
        clean_accuracy = 100. * clean_correct / total
        attack_success_rate = 100. * attack_success / total
        
        return clean_accuracy, attack_success_rate
    
    def save_model(self, path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_architecture': self.model.__class__.__name__
        }, path)
    
    def load_model(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        return self.model


class BinaryClassifierTrainer(ModelTrainer):
    """Specialized trainer for binary classification tasks"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        super().__init__(model, device)
        self.criterion = nn.BCEWithLogitsLoss()
    
    def train_binary(self, train_loader: DataLoader, epochs: int = 10, 
                    lr: float = 0.001):
        """Train binary classifier"""
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, labels in train_loader:
                inputs = inputs.to(self.device)
                labels = labels.float().unsqueeze(1).to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
            
            accuracy = 100. * correct / total
            avg_loss = total_loss / len(train_loader)
            
            print(f'Epoch {epoch+1}: Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    def evaluate_binary(self, test_loader: DataLoader) -> float:
        """Evaluate binary classifier"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(self.device)
                labels = labels.float().unsqueeze(1).to(self.device)
                
                outputs = self.model(inputs)
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        return 100. * correct / total