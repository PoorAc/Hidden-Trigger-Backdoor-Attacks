#!/usr/bin/env python3
from setuptools import setup, find_packages

setup(
    name="hidden_trigger_backdoor",
    version="1.0.0",
    description="Implementation of Hidden Trigger Backdoor Attack",
    author="Research Team",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "numpy>=1.21.0",
        "matplotlib>=3.4.0",
        "scikit-learn>=0.24.0",
        "Pillow>=8.3.0",
        "tqdm>=4.62.0",
    ],
    python_requires=">=3.7",
)