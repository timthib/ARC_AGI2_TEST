"""
Shared utility functions for ARC-AGI VAE heuristics.

This module contains common functions used across all heuristic implementations:
- Data loading and validation
- Grid preprocessing (one-hot encoding)
- Statistics computation
- Model evaluation utilities
- Results loading and saving
- Common visualization utilities
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tensorflow as tf
from tensorflow import keras


def load_data(data_dir="data"):
    """
    Load training and evaluation challenges and solutions.
    
    inputs:
        data_dir (str): Directory containing the data files
        
    returns:
        tuple: (train_challenges, train_solutions, eval_challenges, eval_solutions)
        
    raises:
        FileNotFoundError: If required data files are missing
    """
    data_path = Path(data_dir)
    
    train_challenges_path = data_path / "arc-agi_training_challenges.json"
    train_solutions_path = data_path / "arc-agi_training_solutions.json"
    eval_challenges_path = data_path / "arc-agi_evaluation_challenges.json"
    eval_solutions_path = data_path / "arc-agi_evaluation_solutions.json"
    
    if not train_challenges_path.exists():
        raise FileNotFoundError(f"Training challenges not found at: {train_challenges_path}")
    if not train_solutions_path.exists():
        raise FileNotFoundError(f"Training solutions not found at: {train_solutions_path}")
    if not eval_challenges_path.exists():
        raise FileNotFoundError(f"Evaluation challenges not found at: {eval_challenges_path}")
    if not eval_solutions_path.exists():
        raise FileNotFoundError(f"Evaluation solutions not found at: {eval_solutions_path}")
    
    print("Loading training data...")
    with open(train_challenges_path, 'r') as f:
        train_challenges = json.load(f)
    with open(train_solutions_path, 'r') as f:
        train_solutions = json.load(f)
    
    print("Loading evaluation data...")
    with open(eval_challenges_path, 'r') as f:
        eval_challenges = json.load(f)
    with open(eval_solutions_path, 'r') as f:
        eval_solutions = json.load(f)
    
    print(f"Training tasks: {len(train_challenges)}")
    print(f"Evaluation tasks: {len(eval_challenges)}")
    
    return train_challenges, train_solutions, eval_challenges, eval_solutions


def analyze_dataset(challenges, solutions=None, name="Dataset"):
    """
    Analyze dataset statistics including grid sizes, colors, and task structure.
    
    inputs:
        challenges (dict): Dictionary of challenge tasks
        solutions (dict, optional): Dictionary of solutions for validation
        name (str): Name of the dataset for display
        
    returns:
        dict: Statistics dictionary with keys:
            - num_tasks: Total number of tasks
            - grid_sizes: List of all grid dimensions encountered
            - num_train_examples: List of number of training examples per task
            - num_test_examples: List of number of test examples per task
            - colors_used: Set of all color values used
    """
    stats = {
        'num_tasks': len(challenges),
        'grid_sizes': [],
        'num_train_examples': [],
        'num_test_examples': [],
        'colors_used': set()
    }
    
    for task_id, task in challenges.items():
        stats['num_train_examples'].append(len(task['train']))
        stats['num_test_examples'].append(len(task['test']))
        
        for example in task['train']:
            inp = np.array(example['input'])
            out = np.array(example['output'])
            stats['grid_sizes'].append(inp.shape)
            stats['grid_sizes'].append(out.shape)
            stats['colors_used'].update(inp.flatten().tolist())
            stats['colors_used'].update(out.flatten().tolist())
        
        for example in task['test']:
            inp = np.array(example['input'])
            stats['grid_sizes'].append(inp.shape)
            stats['colors_used'].update(inp.flatten().tolist())
    
    return stats


def pad_grid(grid, target_size):
    """
    Pad or crop a grid to a target size.
    
    If the grid is larger than target_size, returns None (task is skipped).
    If smaller, pads with zeros.
    
    inputs:
        grid (array-like): Input grid as 2D array
        target_size (int): Target size for both height and width
        
    returns:
        np.ndarray: Padded grid of shape (target_size, target_size), or None if too large
    """
    grid = np.array(grid, dtype=np.int32)
    h, w = grid.shape
    
    if h > target_size or w > target_size:
        return None
    
    padded = np.zeros((target_size, target_size), dtype=np.int32)
    padded[:h, :w] = grid
    return padded


def one_hot_encode(grid, num_colors=10):
    """
    Convert integer grid to one-hot encoded representation.
    
    inputs:
        grid (np.ndarray): Integer grid of shape (H, W) with values in [0, num_colors-1]
        num_colors (int): Number of possible color values
        
    returns:
        np.ndarray: One-hot encoded grid of shape (H, W, num_colors)
    """
    grid = np.array(grid, dtype=np.int32)
    one_hot = np.zeros((*grid.shape, num_colors), dtype=np.float32)
    for i in range(num_colors):
        one_hot[..., i] = (grid == i).astype(np.float32)
    return one_hot


def decode_one_hot(one_hot):
    """
    Convert one hot encoded grid back to integer grid.
    
    inputs:
        one_hot (np.ndarray): One hot encoded grid of shape (H, W, num_colors)
        
    returns:
        np.ndarray: Integer grid of shape (H, W)
    """
    return np.argmax(one_hot, axis=-1)


def calculate_accuracy(pred, true):
    """
    Calculate pixel accuracy between predicted and ground truth grids.
    
    inputs:
        pred (np.ndarray): Predicted grid (one-hot or integer)
        true (np.ndarray): Ground truth grid (one-hot or integer)
        
    returns:
        float: Pixel accuracy between 0.0 and 1.0
    """
    if pred.ndim == 3:
        pred_grid = decode_one_hot(pred)
    else:
        pred_grid = pred
    
    if true.ndim == 3:
        true_grid = decode_one_hot(true)
    else:
        true_grid = true
    
    return np.mean(pred_grid == true_grid)


def ensure_results_dir(heuristic_name):
    """
    Ensure results directory exists for a heuristic.
    
    inputs:
        heuristic_name (str): Name of the heuristic (e.g., 'heuristic_1')
        
    returns:
        Path: Path object to the results directory
    """
    results_dir = Path(f"results/{heuristic_name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def load_training_history(results_dir):
    """
    Load training history from JSON file.
    
    inputs:
        results_dir (Path): Path to results directory
        
    returns:
        dict: Training history dictionary
    """
    history_path = results_dir / "training_history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"Training history not found at: {history_path}")
    
    with open(history_path, 'r') as f:
        return json.load(f)


def load_evaluation_results(results_dir):
    """
    Load evaluation results from JSON file.
    
    inputs:
        results_dir (Path): Path to results directory
        
    returns:
        dict: Evaluation results dictionary
    """
    results_path = results_dir / "evaluation_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Evaluation results not found at: {results_path}")
    
    with open(results_path, 'r') as f:
        return json.load(f)


def load_evaluation_data(results_dir, files=None):
    """
    Load evaluation data from numpy files.
    
    inputs:
        results_dir (Path): Path to results directory
        files (list, optional): List of file names to load. If None, loads common files.
            Common files: ['eval_predictions.npy', 'eval_true.npy', 'eval_inputs.npy']
        
    returns:
        dict: Dictionary with loaded arrays, keyed by file name without extension
    """
    if files is None:
        files = ['eval_predictions.npy', 'eval_true.npy', 'eval_inputs.npy']
    
    data = {}
    for file in files:
        file_path = results_dir / file
        if file_path.exists():
            data[file.replace('.npy', '')] = np.load(file_path)
        else:
            # Try without .npy extension
            alt_path = results_dir / file.replace('.npy', '')
            if alt_path.exists():
                data[file.replace('.npy', '')] = np.load(alt_path)
    
    return data


def save_plot(fig, output_path, dpi=150, bbox_inches='tight', close=True):
    """
    Save a matplotlib figure with consistent formatting.
    
    inputs:
        fig: Matplotlib figure object
        output_path (Path or str): Path to save the figure
        dpi (int): Resolution for saved figure
        bbox_inches (str): Bounding box setting
        close (bool): Whether to close the figure after saving
        
    returns:
        Path: Path where figure was saved
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig.savefig(output_path, dpi=dpi, bbox_inches=bbox_inches)
    
    if close:
        plt.close(fig)
    
    return output_path


def plot_training_curves(history, output_path=None, metrics=None):
    """
    Plot training curves for total loss, reconstruction loss, and KL divergence.
    
    inputs:
        history (dict): Training history dictionary
        output_path (Path or str, optional): Path to save the figure
        metrics (list, optional): List of metrics to plot. If None, plots all available.
        
    returns:
        matplotlib.figure.Figure: The figure object
    """
    if metrics is None:
        metrics = ['total_loss', 'recon_loss', 'kl_loss']
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    
    if len(metrics) == 1:
        axes = [axes]
    
    metric_titles = {
        'total_loss': 'Total Loss',
        'recon_loss': 'Reconstruction Loss',
        'kl_loss': 'KL Divergence',
        'loss': 'Loss'
    }
    
    for idx, metric in enumerate(metrics):
        if metric in history:
            axes[idx].plot(history[metric], label='Train', linewidth=2)
            val_metric = f'val_{metric}'
            if val_metric in history:
                axes[idx].plot(history[val_metric], label='Val', linewidth=2)
            
            title = metric_titles.get(metric, metric.replace('_', ' ').title())
            axes[idx].set_title(title, fontweight='bold')
            axes[idx].set_xlabel('Epoch')
            axes[idx].set_ylabel('Loss' if 'loss' in metric.lower() else 'Value')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        save_plot(fig, output_path)
    
    return fig


def load_model_safe(results_dir, model_name):
    """
    Safely load a Keras model from results directory.
    
    inputs:
        results_dir (Path): Path to results directory
        model_name (str): Name of model file (with or without .keras extension)
        
    returns:
        keras.Model: Loaded model
        
    raises:
        FileNotFoundError: If model file doesn't exist
    """
    model_path = results_dir / model_name
    if not model_path.exists():
        # Try with .keras extension
        model_path = results_dir / f"{model_name}.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_name} in {results_dir}")
    
    return keras.models.load_model(model_path)

