"""
Neural network architectures
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """Simplified AlexNet-like architecture for CIFAR10"""
    
    def __init__(self, num_classes=10, return_features=False):
        super(SimpleCNN, self).__init__()
        self.return_features = return_features
        
        # Feature extractor
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Block 2
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # Block 3
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Block 4
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # Block 5
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )
        
        # Feature layers for extraction
        self.feature_layers = {
            'conv1': self.features[0:3],
            'conv2': self.features[3:6],
            'conv3': self.features[6:8],
            'conv4': self.features[8:10],
            'conv5': self.features[10:],
            'pool': nn.Sequential(self.avgpool, nn.Flatten()),
            'fc6': nn.Sequential(self.classifier[0:3]),
            'fc7': nn.Sequential(self.classifier[3:6]),
        }
    
    def forward(self, x, return_features=False):
        features = {}
        
        # Extract features from each layer if needed
        if return_features or self.return_features:
            # Pass through feature layers
            for name, layer in self.feature_layers.items():
                x_layer = layer(x if name == 'conv1' else features.get(list(features.keys())[-1]))
                features[name] = x_layer
            
            # Final classification
            x_final = self.classifier(features['pool'])
            
            return x_final, features
        else:
            # Standard forward pass
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier(x)
            return x
    
    def get_feature_extractor(self, layer_name='conv5'):
        """Get feature extractor up to specified layer"""
        if layer_name == 'fc7':
            return nn.Sequential(
                self.features,
                self.avgpool,
                nn.Flatten(),
                *list(self.classifier.children())[:6]
            )
        elif layer_name == 'fc6':
            return nn.Sequential(
                self.features,
                self.avgpool,
                nn.Flatten(),
                *list(self.classifier.children())[:3]
            )
        elif layer_name == 'pool':
            return nn.Sequential(self.features, self.avgpool, nn.Flatten())
        else:
            # Return convolutional features
            layers = []
            for name, layer in self.feature_layers.items():
                layers.append(layer)
                if name == layer_name:
                    break
            return nn.Sequential(*layers)


class ResNetSmall(nn.Module):
    """Small ResNet for CIFAR10"""
    
    def __init__(self, num_classes=10):
        super(ResNetSmall, self).__init__()
        self.in_channels = 16
        
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # ResNet blocks
        self.layer1 = self._make_layer(16, 2, stride=1)
        self.layer2 = self._make_layer(32, 2, stride=2)
        self.layer3 = self._make_layer(64, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)
    
    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        
        for stride in strides:
            layers.append(ResBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class ResBlock(nn.Module):
    """Residual block for ResNetSmall"""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out