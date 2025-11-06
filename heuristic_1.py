#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARC-AGI Heuristic 1: Naive VAE Baseline

MODEL LOGIC AND STRUCTURE:
--------------------------

This is a baseline approach that tries to learn a direct mapping from input grids to output grids without 
any effort to understand patterns.
The key idea is to use a VAE to compress input grids into a latent space
and then decode them back to output grids. The model doesn't look at multiple examples together
to understand patterns, it just learns to map individual input grids to output grids.

The architecture consists of three main parts:
1. ENCODER: Takes an input grid (variable size) and compresses it into a fixed size latent vector.
   - Uses dense layers to process the flattened grid cells
   - Uses global pooling to handle variable-sized grids (mean + max pooling)
   - Outputs a latent vector z with mean and variance (for VAE)
   
2. DECODER: Takes the latent vector and target dimensions, generates features for each output cell.
   - Takes position coordinates for each cell in the output grid
   - Combines latent features with position information
   - Outputs position-specific features for each cell
   
3. OUTPUT HEAD: Converts position features to color predictions.
   - Simple dense layers that output color class logits

Key design decisions:
- We give the model the true output dimensions (height, width) so it doesn't need to predict them
- This lets us focus on whether the model can learn pixel-level patterns
- The model uses positional encoding so it knows where each cell is in the grid
- We use masked loss to handle variable-sized grids (ignore padding positions)

The training process:
- Takes all training examples and mixes them together (no task structure)
- Each example is just: input grid -> output grid
- Model learns to reconstruct the output from the input
- Uses VAE loss: reconstruction loss + KL divergence (to regularize latent space)

Why this approach:
- It's a simple baseline to see how the model behave with no guidance on how to build outputs.
- If it fails, we know we need more sophisticated pattern recognition
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Input
# layers: building blocks for neural networks (Dense, Conv2D, etc.)
# Model: base class for Keras models - we'll inherit from this
# Input: used to define input shapes for models
from tensorflow.keras.layers import Dense, Flatten, Reshape, Lambda, LayerNormalization
# Dense: fully connected layer (each neuron connected to all inputs)
# Flatten: converts multi-dimensional arrays to 1D
# Reshape: changes tensor shape without changing data
# Lambda: wraps arbitrary Python code as a layer
# LayerNormalization: normalizes inputs across features (like batch norm but per sample)
from pathlib import Path
import matplotlib.pyplot as plt

from shared import (
    load_data, one_hot_encode, decode_one_hot,
    calculate_accuracy, ensure_results_dir,
    save_plot, plot_training_curves
)


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# This sets TensorFlow's log level to only show errors (not warnings/info)


print("="*70)
print("ARC-AGI Heuristic 1: Naive VAE Baseline")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")

# Configuration
NUM_COLORS = 10
LATENT_DIM = 128
BETA = 1.0
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

print(f"\nConfiguration:")
print(f"  Latent dimension: {LATENT_DIM}")
print(f"  Beta (KL weight): {BETA}")
print(f"  Epochs: {EPOCHS}")
print(f"  Batch size: {BATCH_SIZE}")

# Load data
print("\n" + "="*70)
print("Loading Data")
print("="*70)

train_challenges, train_solutions, eval_challenges, eval_solutions = load_data()


class Sampling(layers.Layer):
    """
    Implements the reparameterization trick for VAE.
    
    The VAE needs to sample a random latent vector z from a distribution, but we need gradients to flow
    through this sampling operation so we can train the model.
    Instead of sampling directly (which would break gradients), we:
    Take the mean (z_mean) and log variance (z_log_var) from the encoder
    Sample random noise epsilon from a standard normal distribution N(0,1)
    Compute z = z_mean + exp(0.5 * z_log_var) * epsilon
    
    We basically put the randomness into epsilon, that we are not interested in training so that 
    we can backpropagate the gradients through z_mean and z_log_var.
    
    inputs: Tuple of (z_mean, z_log_var) tensors (z_mean: mean of latent distribution (batch, latent_dim), z_log_var: log variance of latent distribution (batch, latent_dim))
    Returns: z: Sampled latent vector (batch, latent_dim)
    """
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

class GlobalPooling(layers.Layer):
    """
    Global pooling on sequence data.
    
    This layer converts variable length sequences into fixed size vectors.
    We need this because input grids can be different sizes (3x3, 10x10, 30x30, etc.),
    but the encoder needs to output a fixed size latent vector.
    
    After processing grids through dense layers, we have sequences of features, for example:
    - Small grid (3x3 = 9 cells) -> sequence of length 9, each with 128 features
    - Large grid (30x30 = 900 cells) -> sequence of length 900, each with 128 features
    
    We need to aggregate these sequences into a fixed size. This layer does two things:
    1. Takes the mean across all positions (captures average/typical features)
    2. Takes the max across all positions (captures strongest/most prominent features)
    3. Concatenates them together -> fixed size output (256 dimensions: 128 mean + 128 max)
    
    A posteriori comment : This way of pooling is destructing lots of information, we should use CNNs or transformers to preserve spatial structure.
    
    inputs: x: Input tensor of shape (batch, variable_seq_len, feature_dim)
    returns: Output tensor of shape (batch, 2 * feature_dim) - fixed size regardless of input length
    """
    def call(self, x):
        # axis=1 means average across the sequence dimension (the variable length dimension)
        x_mean = tf.reduce_mean(x, axis=1)
        # This finds the strongest feature at each position, then takes max across positions
        x_max = tf.reduce_max(x, axis=1)
        # axis=-1 means concatenate along the last dimension (features)
        # Result: [mean_features, max_features] -> 2 * feature_dim dimensions
        return tf.concat([x_mean, x_max], axis=-1)

# Build model
print("\n" + "="*70)
print("Building VAE Model")
print("="*70)

def build_flexible_vae(num_colors=10, latent_dim=128):
    """
    Builds a flexible (variable size => pooling) VAE architecture that can handle variable size grids.
    
    This function creates the three main components of our VAE model:
    Encoder: compresses input grids into latent vectors
    Decoder: generates features for each output cell from latent vector
    Output head: converts features to color predictions
    
    - Encoder: Input grid (variable size) -> Dense layers -> Global pooling -> 
               Fixed-size latent vector (mean, log_var, sampled z)
    - Decoder: Latent vector z + position coords -> Dense layers -> Position features
    - Output head: Position features -> Dense layers -> Color logits
    
    inputs: num_colors (int): Number of color classes (default: 10 for ARC AGI 2 benchmark)
            latent_dim (int): Dimension of latent space (default: 128)
    returns: tuple: (encoder, decoder, output_head)  (Three separate Keras models)
            We return them separately because we'll combine them in a custom model class
    """
    # Encoder: processes variable length input grids
    input_grid = Input(shape=(None, num_colors), name='input_grid')
    input_dims = Input(shape=(2,), name='input_dims')
    
    # Process variablelength sequence through Dense layers
    # Shape: (batch, variable_seq_len, num_colors) -> (batch, variable_seq_len, 128)
    x = input_grid
    x = Dense(256, activation='relu')(x)
    x = LayerNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = LayerNormalization()(x)
    
    # Global pooling converts variable length to fixed size
    # Shape: (batch, variable_seq_len, 128) -> (batch, 256) [128 mean + 128 max]
    x_pooled = GlobalPooling()(x)
    
    # Combine pooled features with input dimensions
    # Shape: (batch, 256) + (batch, 2) -> (batch, 258)
    x_combined = layers.Concatenate()([x_pooled, input_dims])
    
    x_encoded = Dense(256, activation='relu')(x_combined)
    x_encoded = LayerNormalization()(x_encoded)
    
    z_mean = Dense(latent_dim, name='z_mean')(x_encoded)
    z_log_var = Dense(latent_dim, name='z_log_var')(x_encoded)
    z = Sampling()([z_mean, z_log_var])
    
    encoder = Model(
        inputs=[input_grid, input_dims],
        outputs=[z_mean, z_log_var, z],
        name='encoder')
    
    # Decoder: generates position specific features for each cell in the output grid
    latent_input = Input(shape=(latent_dim,), name='latent_input')
    target_dims = Input(shape=(2,), name='target_dims')
    position_coords = Input(shape=(None, 2), name='position_coords')  # (batch, seq_len, 2) normalized x,y coords
    
    # Process latent + dimensions
    z_dims = layers.Concatenate()([latent_input, target_dims])
    x = Dense(256, activation='relu')(z_dims)
    x = LayerNormalization()(x)
    x = Dense(128, activation='relu')(x)
    
    # Expand to broadcast with positions: (batch, 128) -> (batch, 1, 128)
    x_expanded = Lambda(lambda t: tf.expand_dims(t, 1))(x)
    
    # Process position coordinates: (batch, seq_len, 2) -> (batch, seq_len, 64)
    pos_encoded = Dense(64, activation='relu')(position_coords)
    
    # Combine latent features with position encoding for each cell
    # x_expanded: (batch, 1, 128) needs to be expanded to (batch, seq_len, 128)
    # pos_encoded: (batch, seq_len, 64)
    # We'll use a Lambda layer to tile x_expanded to match pos_encoded's sequence length
    x_tiled = Lambda(lambda inputs: tf.tile(inputs[0], [1, tf.shape(inputs[1])[1], 1]))([x_expanded, pos_encoded])
    combined = layers.Concatenate()([x_tiled, pos_encoded])
    
    # Generate position specific features
    position_features = Dense(128, activation='relu', name='position_features')(combined)
    
    decoder = Model(
        inputs=[latent_input, target_dims, position_coords],
        outputs=position_features,
        name='decoder')
    
    output_head = keras.Sequential([
        Dense(64, activation='relu'),
        Dense(num_colors, activation=None)
    ], name='output_head')
    
    return encoder, decoder, output_head

encoder, decoder, output_head = build_flexible_vae(NUM_COLORS, LATENT_DIM)

print("Model built")
print(f"Encoder parameters: {encoder.count_params():,}")
print(f"Decoder parameters: {decoder.count_params():,}")
# Output head will be built during first forward pass
# We can estimate: Dense(64) + Dense(10) = (128*64 + 64) + (64*10 + 10) = 8,706 parameters


def generate_position_coords(height, width, batch_size=1):
    """
    Generates normalized position coordinates for each cell in a grid.
    
    This function creates position information for each cell in a grid. The decoder
    needs to know where each cell is located (its x, y position) so it can generate
    position aware features. This is important because patterns often depend on location.
    
    For a grid of size height x width, we create coordinates for all cells:
    - Cell at (row=0, col=0) -> (x=0.0, y=0.0)
    - Cell at (row=0, col=1) -> (x=0.5, y=0.0) [if width=3, normalized]
    - Cell at (row=1, col=0) -> (x=0.0, y=0.5) [if height=3, normalized]
    - Cell at (row=1, col=2) -> (x=1.0, y=0.5) [if height=3, normalized]
    
    Coordinates are normalized to [0, 1] so they work well with neural networks
    (unnormalized coordinates like 0-30 would be harder to learn from).
    
    Without position information, the decoder wouldn't know if a cell is at the top-left
    or bottom-right. This positional encoding helps the model understand spatial relationships.
    
    inputs : 
        height (int or Tensor): Height of the grid (number of rows)
        width (int or Tensor): Width of the grid (number of columns)
        batch_size (int or Tensor): Number of samples in batch
            We need to create coordinates for each sample in the batch
    
    Returns:
        Tensor: Shape (batch_size, height*width, 2)  
        First dimension: batch, S
        Second dimension: one coordinate pair per cell (height*width total cells), 
        Third dimension: 2 values (x, y) normalized to [0, 1]
    """
    # tf.cast(): converts tensor to specified dtype (float32 for math operations)
    h = tf.cast(height, tf.float32)
    w = tf.cast(width, tf.float32)
    
    # tf.range(): creates a sequence of numbers [0, 1, 2, ..., n-1]
    # row indices 
    y_coords = tf.range(h)
    x_coords = tf.range(w)
    
    # tf.meshgrid(): creates coordinate grids 
    # For a 3x3 grid:
    # x_grid: [[0,1,2], [0,1,2], [0,1,2]]  (same x for each row)
    # y_grid: [[0,0,0], [1,1,1], [2,2,2]]  (same y for each column)
    x_grid, y_grid = tf.meshgrid(x_coords, y_coords)
    
    # tf.reshape(..., [-1]): flattens the grid to a 1D array
    # For 3x3: [0,1,2,0,1,2,0,1,2] for x, [0,0,0,1,1,1,2,2,2] for y
    # Normalize by dividing by (width-1) and (height-1) to get values in [0, 1]
    # tf.maximum to prevent division by zero if grid is 1x1
    x_flat = tf.reshape(x_grid, [-1]) / tf.maximum(w - 1, 1.0)
    y_flat = tf.reshape(y_grid, [-1]) / tf.maximum(h - 1, 1.0)
    
    # tf.stack(): stacks tensors along a new axis
    # This combines x and y into coordinate pairs: [[x1,y1], [x2,y2], ...]
    coords = tf.stack([x_flat, y_flat], axis=-1)
    
    # tf.expand_dims(): adds a dimension at specified position
    # (seq_len, 2) -> (1, seq_len, 2) to add batch dimension
    coords = tf.expand_dims(coords, 0)
    # tf.tile(): repeats tensor along specified dimensions
    # [1, seq_len, 2] -> [batch_size, seq_len, 2] by repeating batch_size times
    coords = tf.tile(coords, [batch_size, 1, 1])
    
    return coords

def generate_position_coords_for_length(seq_len, batch_size=1):
    """
    Generates normalized position coordinates for a specific sequence length.
    Uses a square-ish grid that matches the sequence length.
    
    inputs: 
        seq_len (int or Tensor): Desired sequence length
        batch_size (int or Tensor): Number of samples in batch
    
    returns:
        Tensor: Shape (batch_size, seq_len, 2) with normalized (x, y) coordinates
    """
    seq_len_int = tf.cast(seq_len, tf.int32)
    # Calculate approximate square dimensions
    dim = tf.cast(tf.math.ceil(tf.sqrt(tf.cast(seq_len_int, tf.float32))), tf.int32)
    
    # Generate coordinates for dim x dim grid
    h = tf.cast(dim, tf.float32)
    w = tf.cast(dim, tf.float32)
    
    y_coords = tf.range(dim, dtype=tf.float32)
    x_coords = tf.range(dim, dtype=tf.float32)
    
    x_grid, y_grid = tf.meshgrid(x_coords, y_coords)
    
    # Flatten and normalize
    x_flat = tf.reshape(x_grid, [-1]) / tf.maximum(w - 1, 1.0)
    y_flat = tf.reshape(y_grid, [-1]) / tf.maximum(h - 1, 1.0)
    
    coords = tf.stack([x_flat, y_flat], axis=-1)
    
    # Trim or pad to match exact sequence length
    dim_sq = dim * dim
    
    def trim_coords():
        return tf.slice(coords, [0, 0], [seq_len_int, 2])
    
    def pad_coords():
        pad_len = seq_len_int - dim_sq
        last_coord = coords[-1:]
        padding = tf.tile(last_coord, [pad_len, 1])
        return tf.concat([coords, padding], axis=0)
    
    coords = tf.cond(
        dim_sq >= seq_len_int,
        trim_coords,
        pad_coords
    )
    
    # Expand to batch
    coords = tf.expand_dims(coords, 0)
    coords = tf.tile(coords, [batch_size, 1, 1])
    
    return coords

class FlexibleVAE(keras.Model):
    """
    Flexible VAE model that handles variable size grids with masked loss.
    
    This model can process grids of any size without resizing or padding.
    It uses a masked loss function to handle variable length sequences properly.
    
    Model architecture:
    - Encodes input grid to latent representation
    - Decodes to position features based on target dimensions
    - Applies output head to generate color predictions per position
    - Uses masked cross entropy loss to ignore padding positions
    """
    def __init__(self, encoder, decoder, output_head, beta=1.0, **kwargs):
        """
        Initialize the FlexibleVAE model.
        
        inputs:
            encoder: Encoder model that maps input grids to latent space
            decoder: Decoder model that maps latent vectors to position features
            output_head: Model that converts position features to color predictions
            beta (float): Weight for KL divergence term in loss (default: 1.0)
        """
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.output_head = output_head
        self.beta = beta
        
        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
    
    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]
    
    def call(self, inputs, training=False):
        """
        Forward pass of the VAE model.
        
        inputs:
            inputs: Tuple of (input_grid, input_dims, target_dims)
                - input_grid: One hot encoded input grid (batch, seq_len, num_colors)
                - input_dims: Input dimensions [height, width] (batch, 2)
                - target_dims: Target output dimensions [height, width] (batch, 2)
            training (bool): Whether in training mode
        
        returns:
            tuple: (logits, z_mean, z_log_var) 
        """
        input_grid, input_dims, target_dims = inputs
        z_mean, z_log_var, z = self.encoder([input_grid, input_dims], training=training)
        
        batch_size = tf.shape(input_grid)[0]
        target_seq_len = tf.shape(input_grid)[1]
        
        # Generate position coordinates for target grid
        target_h = tf.cast(target_dims[0, 0], tf.int32)
        target_w = tf.cast(target_dims[0, 1], tf.int32)
        position_coords = generate_position_coords(target_h, target_w, batch_size)
        
        position_features = self.decoder([z, target_dims, position_coords], training=training)
        
        # Apply output head to get color logits per position
        logits = self.output_head(position_features, training=training)
        
        return logits, z_mean, z_log_var
    
    def _compute_loss(self, input_grid, input_dims, y_grid, target_dims, training=False):
        """
        Helper method to compute loss for both training and validation.
        
        This reduces code duplication between train_step and test_step.
        
        inputs:
            input_grid: One hot encoded input grids
            input_dims: Input dimensions
            y_grid: One hot encoded target output grids
            target_dims: Target output dimensions
            training: Whether in training mode (affects dropout, batch norm, etc.)
        
        returns:
            tuple: (total_loss, reconstruction_loss, kl_loss)
        """
        z_mean, z_log_var, z = self.encoder([input_grid, input_dims], training=training)
        
        batch_size = tf.shape(y_grid)[0]
        target_seq_len = tf.shape(y_grid)[1]
        
        # Generate position coordinates matching the sequence length of y_grid
        position_coords = generate_position_coords_for_length(target_seq_len, batch_size)
        
    
        position_features = self.decoder([z, target_dims, position_coords], training=training)
        
        reconstruction_logits = self.output_head(position_features, training=training)
        
        reconstruction_probs = tf.nn.softmax(reconstruction_logits, axis=-1)
        reconstruction_probs = tf.clip_by_value(reconstruction_probs, 1e-7, 1.0)
        
        cross_entropy = -tf.reduce_sum(y_grid * tf.math.log(reconstruction_probs), axis=-1)
        
        mask = tf.reduce_sum(y_grid, axis=-1)
        mask = tf.cast(mask > 0, tf.float32)
        
        masked_loss = cross_entropy * mask
        reconstruction_loss = tf.reduce_sum(masked_loss) / tf.maximum(tf.reduce_sum(mask), 1.0)
        
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        
        total_loss = reconstruction_loss + self.beta * kl_loss
        
        return total_loss, reconstruction_loss, kl_loss
    
    def train_step(self, data):
        """
        Performs one training step with gradient computation and backpropagation.
        
        Computes reconstruction loss (masked cross-entropy) and KL divergence loss,
        then updates model weights via gradient descent.
        
        inputs:
            data: Tuple of (input_grid, input_dims, y_grid, target_dims, target_cells)
                - input_grid: One hot encoded input grids
                - input_dims: Input dimensions
                - y_grid: One hot encoded target output grids
                - target_dims: Target output dimensions
                - target_cells: Number of cells in target (for padding mask)
        
        returns:
            dict: Training metrics (loss, reconstruction_loss, kl_loss)
        """
        input_grid, input_dims, y_grid, target_dims, target_cells = data
        
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._compute_loss(
                input_grid, input_dims, y_grid, target_dims, training=True
            )
        
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
    
    def test_step(self, data):
        """
        Performs one validation/test step without gradient computation.
        
        Same as train_step but without updating weights. Used for validation
        and testing to evaluate model performance. Called automatically by
        model.fit() when validation_data is provided.
        
        inputs:
            data: Same as train_step
        
        returns:
            dict: Validation metrics (loss, reconstruction_loss, kl_loss)
        """
        input_grid, input_dims, y_grid, target_dims, target_cells = data
        
        total_loss, reconstruction_loss, kl_loss = self._compute_loss(
            input_grid, input_dims, y_grid, target_dims, training=False
        )
        
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

# Prepare training data
print("\n" + "="*70)
print("Preparing Training Data")
print("="*70)

def prepare_training_data(challenges, solutions=None, num_colors=10):
    """
    Prepares training data
    
    This function takes the raw data and converts it into a format
    that our model can use for training. It processes all the input-output pairs
    from all tasks and converts them to one-hot encoding.
    
    Since grids can be different sizes, we can't batch them normally. We store
    the dimensions so we can reshape the flattened arrays back to 2D grids later.
    
    inputs:
        challenges (dict): Dictionary of challenge tasks
            Format: {task_id: {'train': [...], 'test': [...]}}
        solutions (dict, optional): Dictionary of solutions for test examples
        num_colors (int): Number of color classes (default: 10)
         
    
    returns:
        tuple: (X_grids, X_dims, y_grids, y_dims, y_cells)
        
    """
    X_grids, X_dims, y_grids, y_dims, y_cells = [], [], [], [], []
    
    for task_id, task in challenges.items():
        # Process training examples
        for example in task['train']:
            input_grid = np.array(example['input'])
            h_in, w_in = input_grid.shape
            input_flat = input_grid.flatten()
            input_onehot = np.eye(num_colors)[input_flat]
            
            output_grid = np.array(example['output'])
            h_out, w_out = output_grid.shape
            output_flat = output_grid.flatten()
            output_onehot = np.eye(num_colors)[output_flat]
            
            X_grids.append(input_onehot)
            X_dims.append([h_in, w_in])
            y_grids.append(output_onehot)
            y_dims.append([h_out, w_out])
            y_cells.append([h_out * w_out])
        
        # Process test examples with solutions if available
        if solutions and task_id in solutions:
            for idx, test_example in enumerate(task['test']):
                if idx < len(solutions[task_id]):
                    input_grid = np.array(test_example['input'])
                    h_in, w_in = input_grid.shape
                    input_flat = input_grid.flatten()
                    input_onehot = np.eye(num_colors)[input_flat]
                    
                    output_grid = np.array(solutions[task_id][idx])
                    h_out, w_out = output_grid.shape
                    output_flat = output_grid.flatten()
                    output_onehot = np.eye(num_colors)[output_flat]
                    
                    X_grids.append(input_onehot)
                    X_dims.append([h_in, w_in])
                    y_grids.append(output_onehot)
                    y_dims.append([h_out, w_out])
                    y_cells.append([h_out * w_out])
    
    return X_grids, X_dims, y_grids, y_dims, y_cells

X_grids, X_dims, y_grids, y_dims, y_cells = prepare_training_data(
    train_challenges, train_solutions, NUM_COLORS
)

print(f"Training examples: {len(X_grids)}")

# Group samples by output dimensions first, then split train/val
from collections import defaultdict
size_groups = defaultdict(list)

for i in range(len(X_grids)):
    # Use output dimensions as key (h, w)
    size_key = (int(y_dims[i][0]), int(y_dims[i][1]))
    size_groups[size_key].append(i)

# Create train/val split respecting size groups
train_indices = []
val_indices = []

for size_key in sorted(size_groups.keys()):
    indices = size_groups[size_key]
    np.random.shuffle(indices)
    
    # Split this size group 90/10
    n_train = int(0.9 * len(indices))
    train_indices.extend(indices[:n_train])
    val_indices.extend(indices[n_train:])

print(f"Train examples: {len(train_indices)}, Val examples: {len(val_indices)}")

def create_dataset_from_indices(X_grids, X_dims, y_grids, y_dims, y_cells, indices, batch_size=32):
    """
    Creates a TensorFlow dataset from indexed training data.
    
    This function converts our Python lists/arrays into a TensorFlow Dataset,
    for more efficient training. It also handles batching and padding.
    
    Creates a generator function that yields one sample at a time
    Uses tf.data.Dataset.from_generator() to create a dataset from the generator
    Uses padded_batch() to group samples into batches
    Since samples can be different sizes, padding adds zeros to make them the same size
    Uses prefetch() to load data ahead of time (makes training faster)
    
    The indices are pre-sorted so samples with the same output dimensions are together.
    This means when we batch them, they'll have the same size (or close to it),
    reducing the amount of padding needed. Padding is inefficient, so this helps.
    

    TensorFlow needs all tensors in a batch to have the same shape. If one sample
    has 9 cells and another has 900 cells, we pad the smaller one to 900 with zeros.
    We use masks later to ignore these padded positions in the loss function.
    
    inputs:
        X_grids, X_dims, y_grids, y_dims, y_cells: Full dataset arrays/lists
            All the training data we prepared earlier
        indices: Pre sorted indices (already grouped by size)
            These tell us which samples to include and in what order
        batch_size (int): Number of samples per batch (default: 32)
            Larger batches = more stable gradients but more memory
    
    returns:
        tf.data.Dataset: A TensorFlow dataset ready for training
            This can be passed directly to model.fit() for training
    """
    def generator():
        for idx in indices:
            yield (X_grids[idx], X_dims[idx], y_grids[idx], y_dims[idx], y_cells[idx])
    
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(None, NUM_COLORS), dtype=tf.float32),
            tf.TensorSpec(shape=(2,), dtype=tf.float32),
            tf.TensorSpec(shape=(None, NUM_COLORS), dtype=tf.float32),
            tf.TensorSpec(shape=(2,), dtype=tf.float32),
            tf.TensorSpec(shape=(1,), dtype=tf.int32),
        )
    )
    
    dataset = dataset.padded_batch(
        batch_size,
        padding_values=(0.0, 0.0, 0.0, 0.0, 0)
    )
    
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset_from_indices(
    X_grids, X_dims, y_grids, y_dims, y_cells, train_indices, BATCH_SIZE
)
val_dataset = create_dataset_from_indices(
    X_grids, X_dims, y_grids, y_dims, y_cells, val_indices, BATCH_SIZE
)


# Train model
print("\n" + "="*70)
print("Training Model")
print("="*70)

vae = FlexibleVAE(encoder, decoder, output_head, beta=BETA)
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE))

history = vae.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    verbose=1
)

print(f"\nTraining done")
print(f"Final train loss: {history.history['loss'][-1]:.4f}")
if 'val_loss' in history.history:
    print(f"Final val loss: {history.history['val_loss'][-1]:.4f}")

# Save model and results
results_dir = ensure_results_dir("heuristic_1")
print(f"\nSaving model to {results_dir}")

encoder.save(results_dir / "encoder.keras")
decoder.save(results_dir / "decoder.keras")
output_head.save(results_dir / "output_head.keras")
# Note: Full VAE model not saved as it requires custom serialization
# The model can be reconstructed from encoder, decoder, and output_head components

# Save training history
history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
with open(results_dir / "training_history.json", 'w') as f:
    json.dump(history_dict, f, indent=2)

# Evaluate on evaluation set
print("\n" + "="*70)
print("Evaluating the model")
print("="*70)

def evaluate_model(vae, challenges, solutions, num_colors=10):
    """
    Evaluates the VAE model on evaluation challenges.
    
    Test the trained model on evaluation data and computes how well it performs.
    It makes predictions for each test case and compares them to the ground truth solutions.
 
    """
    accuracies = []
    exact_matches = 0
    evaluated_samples = 0
    predictions_list = []
    true_list = []
    inputs_list = []
    input_dims_list = []
    output_dims_list = []
    
    for task_id, task in challenges.items():
        if task_id not in solutions:
            continue
            
        for test_idx, test_example in enumerate(task['test']):
            if test_idx >= len(solutions[task_id]):
                continue
                
            input_grid = np.array(test_example['input'])
            h_in, w_in = input_grid.shape
            input_flat = input_grid.flatten()
            input_onehot = np.eye(num_colors)[input_flat]
            input_dims = np.array([[h_in, w_in]], dtype=np.float32)
            
            true_output = np.array(solutions[task_id][test_idx])
            h_out, w_out = true_output.shape
            target_dims = np.array([[h_out, w_out]], dtype=np.float32)
            
            input_batch = np.expand_dims(input_onehot, 0)
            z_mean, z_log_var, z = vae.encoder.predict([input_batch, input_dims], verbose=0)
            
            # Generate position coordinates for output grid
            position_coords = generate_position_coords(h_out, w_out, batch_size=1)
            
            position_features = vae.decoder.predict([z, target_dims, position_coords], verbose=0)
            
            pred_logits = vae.output_head.predict(position_features, verbose=0)
            pred_probs = tf.nn.softmax(pred_logits[0], axis=-1).numpy()
            pred_colors = np.argmax(pred_probs, axis=-1).reshape(h_out, w_out)
            
            accuracy = np.mean(pred_colors == true_output)
            accuracies.append(accuracy)
            
            if accuracy == 1.0:
                exact_matches += 1
            
            # Store for analysis
            predictions_list.append(pred_probs)
            true_list.append(np.eye(num_colors)[true_output.flatten()])
            inputs_list.append(input_onehot)
            input_dims_list.append([h_in, w_in])
            output_dims_list.append([h_out, w_out])
            
            evaluated_samples += 1
    
    return np.array(accuracies), exact_matches, evaluated_samples, predictions_list, true_list, inputs_list, input_dims_list, output_dims_list

all_accuracies, exact_matches, evaluated_samples, predictions_list, true_list, inputs_list, input_dims_list, output_dims_list = evaluate_model(
    vae, eval_challenges, eval_solutions, NUM_COLORS
)

print(f"Evaluation Results:")
print(f"  Tasks evaluated: {evaluated_samples}")
print(f"  Exact matches: {exact_matches} ({exact_matches/evaluated_samples*100:.2f}%)")
print(f"  Mean pixel accuracy: {all_accuracies.mean()*100:.2f}% ± {all_accuracies.std()*100:.2f}%")
print(f"  Median pixel accuracy: {np.median(all_accuracies)*100:.2f}%")

# Save evaluation results
eval_results = {
    'total_tasks': int(evaluated_samples),
    'exact_matches': int(exact_matches),
    'exact_match_rate': float(exact_matches / max(1, evaluated_samples)),
    'mean_pixel_accuracy': float(all_accuracies.mean()),
    'std_pixel_accuracy': float(all_accuracies.std()),
    'median_pixel_accuracy': float(np.median(all_accuracies)),
    'min_accuracy': float(all_accuracies.min()),
    'max_accuracy': float(all_accuracies.max()),
    'accuracies': [float(a) for a in all_accuracies]
}

with open(results_dir / "evaluation_results.json", 'w') as f:
    json.dump(eval_results, f, indent=2)

# Save predictions for analysis (convert to numpy arrays)
if predictions_list:
    max_len = max(p.shape[0] for p in predictions_list)
    padded_predictions = []
    padded_true = []
    padded_inputs = []
    
    for p, t, i in zip(predictions_list, true_list, inputs_list):
        pad_p = np.zeros((max_len, NUM_COLORS))
        pad_t = np.zeros((max_len, NUM_COLORS))
        pad_i = np.zeros((max_len, NUM_COLORS))
        
        pad_p[:p.shape[0]] = p
        pad_t[:t.shape[0]] = t
        pad_i[:i.shape[0]] = i
        
        padded_predictions.append(pad_p)
        padded_true.append(pad_t)
        padded_inputs.append(pad_i)
    
    np.save(results_dir / "eval_predictions.npy", np.array(padded_predictions))
    np.save(results_dir / "eval_true.npy", np.array(padded_true))
    np.save(results_dir / "eval_inputs.npy", np.array(padded_inputs))

print(f"\nResults saved to {results_dir}")


# Analysis Section

print("\n" + "="*70)
print("Running Analysis")
print("="*70)

analysis_dir = ensure_results_dir("heuristic_1/analysis")

print(f"\nEvaluation Results :")
print(f"  Total tasks: {eval_results['total_tasks']}")
print(f"  Exact matches: {eval_results['exact_matches']}")
print(f"  Mean pixel accuracy: {eval_results['mean_pixel_accuracy']*100:.2f}%")
if 'reconstruction_loss' in history_dict:
    print(f"  Reconstruction loss (final): {history_dict['reconstruction_loss'][-1]:.4f}")
if 'kl_loss' in history_dict:
    print(f"  KL divergence (final): {history_dict['kl_loss'][-1]:.4f}")

# Training curves
plot_training_curves(history_dict, analysis_dir / "training_curves.png")
print(f"  Saved: {analysis_dir / 'training_curves.png'}")

# Input vs Output Reconstruction
if predictions_list and true_list and inputs_list:
    num_samples = min(10, len(predictions_list))
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Reconstruct grids from stored data using stored dimensions
        input_grid = decode_one_hot(inputs_list[i])
        true_output = decode_one_hot(true_list[i])
        pred_output = decode_one_hot(predictions_list[i])
        
        # Use stored dimensions to reshape properly
        h_in, w_in = input_dims_list[i]
        h_out, w_out = output_dims_list[i]
        
        # Reshape to 2D using stored dimensions
        if len(input_grid.shape) == 1 and len(input_grid) == h_in * w_in:
            input_grid = input_grid.reshape(h_in, w_in)
        
        if len(true_output.shape) == 1 and len(true_output) == h_out * w_out:
            true_output = true_output.reshape(h_out, w_out)
        
        if len(pred_output.shape) == 1 and len(pred_output) == h_out * w_out:
            pred_output = pred_output.reshape(h_out, w_out)
        
        # Only plot if we successfully reshaped to 2D
        if len(input_grid.shape) == 2:
            axes[i, 0].imshow(input_grid, cmap='tab10', vmin=0, vmax=9)
            axes[i, 0].set_title(f'Input {i+1}', fontsize=10)
            axes[i, 0].axis('off')
        else:
            axes[i, 0].text(0.5, 0.5, f'Cannot reshape\n{len(input_grid)} cells', 
                           ha='center', va='center', transform=axes[i, 0].transAxes)
            axes[i, 0].axis('off')
        
        if len(true_output.shape) == 2:
            axes[i, 1].imshow(true_output, cmap='tab10', vmin=0, vmax=9)
            axes[i, 1].set_title('True Output', fontsize=10)
            axes[i, 1].axis('off')
            
            if len(pred_output.shape) == 2:
                acc = np.mean(pred_output == true_output)
                axes[i, 2].imshow(pred_output, cmap='tab10', vmin=0, vmax=9)
                axes[i, 2].set_title(f'Predicted (Acc: {acc*100:.1f}%)', fontsize=10)
                axes[i, 2].axis('off')
            else:
                axes[i, 2].text(0.5, 0.5, 'Cannot reshape', 
                               ha='center', va='center', transform=axes[i, 2].transAxes)
                axes[i, 2].axis('off')
        else:
            axes[i, 1].text(0.5, 0.5, f'Cannot reshape\n{len(true_output)} cells', 
                           ha='center', va='center', transform=axes[i, 1].transAxes)
            axes[i, 1].axis('off')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    save_plot(fig, analysis_dir / "input_output_reconstruction.png")
    print(f"  Saved: {analysis_dir / 'input_output_reconstruction.png'}")

# Latent Space Sampling
num_samples = 16
random_z = np.random.normal(0, 1, (num_samples, LATENT_DIM))

fig, axes = plt.subplots(4, 4, figsize=(12, 12))
axes = axes.flatten()

# Use average dimensions for sampling
avg_dims = np.array([[15, 15]], dtype=np.float32)  # Rough average
sample_h, sample_w = 15, 15

for i in range(num_samples):
    z_sample = tf.expand_dims(random_z[i], 0)
    
    # Generate position coordinates
    position_coords = generate_position_coords(sample_h, sample_w, batch_size=1)
    
    position_features = decoder.predict([z_sample, avg_dims, position_coords], verbose=0)
    
    pred_logits = output_head.predict(position_features, verbose=0)
    pred_probs = tf.nn.softmax(pred_logits[0], axis=-1).numpy()
    grid = decode_one_hot(pred_probs)
    
    if len(grid.shape) == 1:
        grid = grid.reshape(15, 15)
    
    axes[i].imshow(grid, cmap='tab10', vmin=0, vmax=9)
    axes[i].set_title(f'Sample {i+1}', fontsize=8)
    axes[i].axis('off')

plt.suptitle('Latent Space Sampling (Random N(0,1) samples)', fontsize=14, fontweight='bold')
plt.tight_layout()
save_plot(fig, analysis_dir / "latent_space_sampling.png")
print(f"  Saved: {analysis_dir / 'latent_space_sampling.png'}")

# Latent Space Interpolation 
if inputs_list and len(inputs_list) >= 2:
    # Encode two inputs using stored dimensions
    input1 = inputs_list[0]
    input2 = inputs_list[1]
    
    # Use stored dimensions instead of estimating
    h1, w1 = input_dims_list[0]
    h2, w2 = input_dims_list[1]
    
    input_dims1 = np.array([[h1, w1]], dtype=np.float32)
    input_dims2 = np.array([[h2, w2]], dtype=np.float32)
    
    input_batch1 = np.expand_dims(input1, 0)
    input_batch2 = np.expand_dims(input2, 0)
    
    z1_mean, z1_log_var, z1 = encoder.predict([input_batch1, input_dims1], verbose=0)
    z2_mean, z2_log_var, z2 = encoder.predict([input_batch2, input_dims2], verbose=0)
    
    z1_val = z1[0]
    z2_val = z2[0]
    
    num_interpolations = 10
    fig, axes = plt.subplots(2, num_interpolations, figsize=(20, 4))
    
    # Show original inputs
    grid1 = decode_one_hot(input1)
    grid2 = decode_one_hot(input2)
    if len(grid1.shape) == 1:
        grid1 = grid1.reshape(h1, w1)
    if len(grid2.shape) == 1:
        grid2 = grid2.reshape(h2, w2)
    
    axes[0, 0].imshow(grid1, cmap='tab10', vmin=0, vmax=9)
    axes[0, 0].set_title('Input 1', fontsize=8)
    axes[0, 0].axis('off')
    
    axes[0, num_interpolations-1].imshow(grid2, cmap='tab10', vmin=0, vmax=9)
    axes[0, num_interpolations-1].set_title('Input 2', fontsize=8)
    axes[0, num_interpolations-1].axis('off')
    
    # Interpolate
    avg_h = (h1 + h2) // 2
    avg_w = (w1 + w2) // 2
    target_dims = np.array([[avg_h, avg_w]], dtype=np.float32)
    
    # Generate position coordinates for interpolation
    position_coords = generate_position_coords(avg_h, avg_w, batch_size=1)
    
    for i in range(num_interpolations):
        alpha = i / (num_interpolations - 1)
        z_interp = (1 - alpha) * z1_val + alpha * z2_val
        z_interp_tensor = tf.expand_dims(z_interp, 0)
        
        position_features = decoder.predict([z_interp_tensor, target_dims, position_coords], verbose=0)
        
        pred_logits = output_head.predict(position_features, verbose=0)
        pred_probs = tf.nn.softmax(pred_logits[0], axis=-1).numpy()
        grid = decode_one_hot(pred_probs)
        
        if len(grid.shape) == 1:
            grid = grid.reshape(avg_h, avg_w)
        
        axes[1, i].imshow(grid, cmap='tab10', vmin=0, vmax=9)
        axes[1, i].set_title(f'α={alpha:.1f}', fontsize=8)
        axes[1, i].axis('off')
    
    plt.suptitle('Latent Space Interpolation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, analysis_dir / "latent_space_interpolation.png")
    print(f"  Saved: {analysis_dir / 'latent_space_interpolation.png'}")

# KL Divergence Analysis
if inputs_list and len(inputs_list) > 0:
    z_means = []
    z_log_vars = []
    
    batch_size = 32
    for i in range(0, min(100, len(inputs_list)), batch_size):
        batch_inputs = []
        batch_dims = []
        
        for j in range(i, min(i + batch_size, len(inputs_list))):
            inp = inputs_list[j]
            h = int(np.sqrt(len(inp)))
            w = len(inp) // h
            batch_inputs.append(inp)
            batch_dims.append([h, w])
        
        if batch_inputs:
            # Pad to same length
            max_len = max(len(inp) for inp in batch_inputs)
            padded_inputs = []
            for inp in batch_inputs:
                pad = np.zeros((max_len, NUM_COLORS))
                pad[:len(inp)] = inp
                padded_inputs.append(pad)
            
            batch_tensor = np.array(padded_inputs)
            batch_dims_tensor = np.array(batch_dims, dtype=np.float32)
            
            z_mean, z_log_var, _ = encoder.predict([batch_tensor, batch_dims_tensor], verbose=0)
            z_means.extend(z_mean)
            z_log_vars.extend(z_log_var)
    
    if z_means:
        z_means = np.array(z_means)
        z_log_vars = np.array(z_log_vars)
        
        kl_per_dim = 0.5 * (1 + z_log_vars - np.square(z_means) - np.exp(z_log_vars))
        kl_total = np.mean(kl_per_dim, axis=0)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(kl_total)
        axes[0].set_title('KL Divergence per Latent Dimension', fontweight='bold')
        axes[0].set_xlabel('Dimension')
        axes[0].set_ylabel('KL Divergence')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].hist(kl_total, bins=20, edgecolor='black')
        axes[1].set_title('Distribution of KL Divergence', fontweight='bold')
        axes[1].set_xlabel('KL Divergence')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_plot(fig, analysis_dir / "kl_divergence_analysis.png")
        print(f"  Saved: {analysis_dir / 'kl_divergence_analysis.png'}")

# Summary report
print("\n" + "="*70)
print("Analysis Summary")
print("="*70)
if 'reconstruction_loss' in history_dict:
    print(f"Reconstruction Loss (final): {history_dict['reconstruction_loss'][-1]:.4f}")
if 'kl_loss' in history_dict:
    print(f"KL Divergence (final): {history_dict['kl_loss'][-1]:.4f}")
print(f"Mean Pixel Accuracy: {eval_results['mean_pixel_accuracy']*100:.2f}%")
print(f"Exact Matches: {eval_results['exact_matches']}/{eval_results['total_tasks']}")

print(f"\nAll analysis plots saved to: {analysis_dir}")
print("Training and analysis complete")
