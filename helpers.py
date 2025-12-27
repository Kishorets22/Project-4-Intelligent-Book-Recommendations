"""
Helper utility functions
"""

import yaml
from pathlib import Path
import json


def load_config(config_path='config/config.yaml'):
    """
    Load configuration from YAML file
    
    Parameters:
    -----------
    config_path : str
        Path to the configuration file
    
    Returns:
    --------
    dict
        Configuration dictionary
    """
    base_path = Path(__file__).parent.parent.parent
    full_path = base_path / config_path
    
    with open(full_path, 'r') as file:
        config = yaml.safe_load(file)
    
    return config


def save_metrics(metrics_dict, filepath):
    """
    Save evaluation metrics to JSON file
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary containing metrics
    filepath : str
        Path to save the metrics file
    """
    with open(filepath, 'w') as f:
        json.dump(metrics_dict, f, indent=4)


def load_metrics(filepath):
    """
    Load evaluation metrics from JSON file
    
    Parameters:
    -----------
    filepath : str
        Path to the metrics file
    
    Returns:
    --------
    dict
        Dictionary containing metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    return metrics


