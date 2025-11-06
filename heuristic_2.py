# ============================================================
# HEURISTIC 2: PATTERN-AWARE VAE
# Full Script with ALL Operations as Keras Layers
# ============================================================

"""
ARC-AGI Heuristic 2: Pattern Aware VAE

Instead of just learning input->output mappings, this model tries to understand the pattern from
example pairs and then apply that pattern to new inputs.

The architecture consists of several components:

1. Grid encoder:
    Encodes individual grids (input or output) into embeddings using convolutional
    layers to extract spatial features. Outputs a fixed size embedding vector for each grid.

2. Pattern encoder:
    Processes all example input-output pairs together. Encodes each pair (input embedding
    + output embedding) into a pair embedding. Uses a SetTransformer with self attention
    to allow examples to relate to each other. Outputs a pattern context that represents
    what the pattern is.

3. Test input encoder:
    Encodes the test input grid using the same grid encoder.

4. Fusion:
    Combines the pattern context with the test input embedding. This tells the model
    which pattern to apply to the new input.

5. VAE bottleneck:
    Variational Autoencoder structure that regularizes the latent space. Encodes the
    fused input to latent parameters (mean and variance) then samples a point z from
    the latent space.

6. Decoder with cross attention:
    Takes the latent vector and uses cross attention to the pattern context. This allows
    the decoder to look back at the examples while generating the output grid. Uses
    convolutional layers to generate the output grid.

Differences from Heuristic 1:
Looks at multiple examples together (not just one input->output).
Uses attention mechanisms to reuse example patterns.
Pattern aware, we explicitly tries to learn and apply patterns.
More complex but potentially more powerful.

"""

import json

import os

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle

print("\n" + "="*60)
print("HEURISTIC 2: PATTERN-AWARE VAE")
print("="*60)

# Configuration

NUM_COLORS = 10
MAX_GRID_SIZE = 30
MAX_EXAMPLES = 10

GRID_EMBED_DIM = 256
PATTERN_DIM = 512
LATENT_DIM = 256
HIDDEN_DIM = 512
NUM_HEADS = 8

BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-4
BETA = 0.01  # KL weight


DATA_DIR = 'data'

if os.path.exists(os.path.join(DATA_DIR, 'arc-agi_training_challenges.json')):
    TRAIN_CHALLENGES_PATH = os.path.join(DATA_DIR, 'arc-agi_training_challenges.json')
    TRAIN_SOLUTIONS_PATH = os.path.join(DATA_DIR, 'arc-agi_training_solutions.json')
    EVAL_CHALLENGES_PATH = os.path.join(DATA_DIR, 'arc-agi_evaluation_challenges.json')
    EVAL_SOLUTIONS_PATH = os.path.join(DATA_DIR, 'arc-agi_evaluation_solutions.json')

else:
    raise FileNotFoundError("Could not find data files. Please ensure data files are in 'data/' directory or Kaggle path.")

MODEL_SAVE_PATH = 'results/heuristic_2/model.keras'
RESULTS_DIR = 'results/heuristic_2'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ARC color palette
ARC_COLORS = [
    '#000000',  # 0: black
    '#0074D9',  # 1: blue
    '#FF4136',  # 2: red
    '#2ECC40',  # 3: green
    '#FFDC00',  # 4: yellow
    '#AAAAAA',  # 5: grey
    '#F012BE',  # 6: magenta
    '#FF851B',  # 7: orange
    '#7FDBFF',  # 8: sky
    '#870C25',  # 9: brown
]
ARC_CMAP = ListedColormap(ARC_COLORS)
ERROR_COLORS = ['#2ECC40', '#FF4136']  # green for correct, red for wrong
ERROR_CMAP = ListedColormap(ERROR_COLORS)

print(f"\nConfiguration:")
print(f"   Max Grid Size: {MAX_GRID_SIZE}x{MAX_GRID_SIZE}")
print(f"   Max Examples: {MAX_EXAMPLES}")
print(f"   Grid Embedding: {GRID_EMBED_DIM}")
print(f"   Pattern Dim: {PATTERN_DIM}")
print(f"   Latent Dim: {LATENT_DIM}")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Epochs: {EPOCHS}")




# Custom layers (shared across training and evaluation)

class GridEncoder(layers.Layer):
    """
    Encodes a grid into an embedding.
    
    Takes a 2D grid (input or output) and converts it into a fixed-size vector
    representation. Uses convolutional layers to extract spatial features, then
    applies global average pooling to convert 2D features to 1D. A dense layer
    produces the final embedding.
    
    Since grids can be different sizes, we pad them to a fixed size (30x30).
    The mask indicates which pixels are real (value 1) and which are padding (value 0).
    Applies the mask before pooling so padding pixels don't affect the result.
    
    inputs: embed_dim (int): Size of the output embedding vector
    returns: Output tensor of shape (batch, embed_dim)
    """
    def __init__(self, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.conv1 = layers.Conv2D(64, 3, padding='same', activation='relu')
        self.conv2 = layers.Conv2D(128, 3, padding='same', activation='relu')
        self.pool = layers.GlobalAveragePooling2D()
        self.dense = layers.Dense(embed_dim)
        
    def call(self, grid, mask):
        # grid: (batch, H, W, C+1), input grid with one hot encoded colors
        # mask: (batch, H, W), 1 for real pixels, 0 for padding
        import tensorflow as tf
        x = self.conv1(grid)
        x = self.conv2(x)
        # Applies mask before pooling to ignore padding pixels
        mask_expanded = tf.expand_dims(mask, -1)
        x = x * mask_expanded
        x = self.pool(x)
        return self.dense(x)

class StackLayer(layers.Layer):
    """Stacks tensors along specified axis."""
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
    
    def call(self, tensor_list):
        import tensorflow as tf
        return tf.stack(tensor_list, axis=self.axis)

class MaskValidationLayer(layers.Layer):
    """ We pad examples pairs to max_examples. This means createing false examples to pad the batch. 
    Creates validation mask from input masks indicating which examples are valid.
    This just allow to distinguish real examples from padded ones."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, masks):
        # masks: (batch, max_examples, H, W)
        # Returns: (batch, max_examples), True if example is valid
        import tensorflow as tf
        return tf.reduce_sum(masks, axis=[2, 3]) > 0

class SetTransformer(layers.Layer):
    """
    Permutation invariant (order of examples doesn't matter) set encoding with self attention.
    
    Uses self attention where each example attends to all other examples, allowing
    examples to relate to each other. Applies layer normalization and residual
    connections for training stability. Processes attention output through a
    feed forward network with two dense layers.
    
    Self attention allows the model to find relationships between examples. For instance,
    if examples show similar patterns, the attention mechanism can learn to connect them,
    helping the model understand the common pattern across all examples.
    
    inputs: 
        embed_dim: Dimension of the embeddings
        num_heads: Number of attention heads
    returns: Output tensor of shape (batch, num_examples, embed_dim)
    """
    def __init__(self, embed_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads
        )
        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()
        self.ffn = keras.Sequential([
            layers.Dense(embed_dim * 2, activation='relu'),
            layers.Dense(embed_dim)
        ])
        
    def call(self, x, mask=None):
        # x: (batch, num_examples, embed_dim), set of example embeddings
        # mask: (batch, num_examples), which examples are valid (not padding)
        import tensorflow as tf
        attention_mask = None
        if mask is not None:
            # Reshapes mask for attention: (batch, 1, 1, num_examples), padding examples are ignored
            attention_mask = mask[:, tf.newaxis, tf.newaxis, :]
        attn_output = self.attention(query=x, value=x, key=x, attention_mask=attention_mask)
        # Residual connection with layer normalization : adds the input to the output of attention
        x = self.layernorm1(x + attn_output)
        # Processes attention output through feed forward network
        ffn_output = self.ffn(x)
        # Another residual connection
        x = self.layernorm2(x + ffn_output)
        return x

class CrossAttentionDecoder(layers.Layer):
    """Decoder with cross attention to pattern context."""
    def __init__(self, hidden_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.cross_attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=hidden_dim // num_heads
        )
        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()
        self.ffn = keras.Sequential([
            layers.Dense(hidden_dim * 2, activation='relu'),
            layers.Dense(hidden_dim)
        ])
        
    def call(self, latent, pattern_context):
        # latent: (batch, hidden_dim)
        # pattern_context: (batch, num_examples, pattern_dim)
        import tensorflow as tf
        latent_expanded = tf.expand_dims(latent, 1)
        # Applies cross attention to pattern context
        attn_output = self.cross_attention(
            query=latent_expanded,
            value=pattern_context,
            key=pattern_context
        )
        x = self.layernorm1(latent_expanded + attn_output)
        # Processes through feed forward network
        ffn_output = self.ffn(x)
        x = self.layernorm2(x + ffn_output)
        return tf.squeeze(x, axis=1)

class SamplingLayer(layers.Layer):
    """Implements VAE reparameterization trick for sampling from latent distribution."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, inputs):
        import tensorflow as tf
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

class ZeroLayer(layers.Layer):
    """Creates zeros from input shape for graph connectivity without affecting computation.
    This will ensure that test_out_dims is part of the computation graph so it can be used during inference
    kwargs = pass additional arguments to the parent class without having to list them all"""
    def __init__(self, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
    
    def call(self, inputs):
        import tensorflow as tf
        batch = tf.shape(inputs)[0]
        return tf.zeros((batch, self.output_dim), dtype=tf.float32)
    
    def get_config(self):
        config = super().get_config()
        config.update({'output_dim': self.output_dim})
        return config



# DATA PREPARATION FUNCTIONS

def grid_to_onehot(grid, num_colors=10, max_size=30):
    """Converts grid to padded one hot matrix with mask.
    
    Shifts grid values by 1 to reserve 0 for padding, pads to max_size,
    then one hot encodes. Creates mask indicating valid pixels.
    
    Returns:
        onehot: One hot encoded grid with padding token
        mask: Binary mask (1 for valid, 0 for padding)
        (h, w): Original grid dimensions
    """
    h, w = grid.shape
    grid_shifted = grid + 1
    padded = np.zeros((max_size, max_size), dtype=np.int32)
    padded[:h, :w] = grid_shifted
    onehot = np.eye(num_colors + 1, dtype=np.float32)[padded]
    mask = np.zeros((max_size, max_size), dtype=np.float32)
    mask[:h, :w] = 1.0
    return onehot, mask, (h, w)

def onehot_to_grid(onehot, original_dims, num_colors=10):
    """Converts one hot encoding back to grid.
    
    Takes argmax to get color indices, extracts original dimensions,
    shifts back by 1, and clips to valid color range.
    """
    h, w = original_dims
    grid_full = np.argmax(onehot, axis=-1)
    grid = grid_full[:h, :w]
    grid = grid - 1
    return np.clip(grid, 0, num_colors - 1).astype(np.int32)

def prepare_task_data(task, solution, num_colors=10, max_grid_size=30, max_examples=10):
    """Prepares a single task for training.
    
    Converts example input-output pairs and test case to one hot encoded grids
    with masks. Pads examples to max_examples and returns all data in model format.
    """
    train_examples = task['train'][:max_examples]
    
    example_inputs = []
    example_outputs = []
    example_masks_in = []
    example_masks_out = []
    
    for ex in train_examples:
        inp_grid = np.array(ex['input'])
        out_grid = np.array(ex['output'])
        inp_onehot, inp_mask, _ = grid_to_onehot(inp_grid, num_colors, max_grid_size)
        out_onehot, out_mask, _ = grid_to_onehot(out_grid, num_colors, max_grid_size)
        example_inputs.append(inp_onehot)
        example_outputs.append(out_onehot)
        example_masks_in.append(inp_mask)
        example_masks_out.append(out_mask)
    
    # Pads to max_examples with zero arrays
    while len(example_inputs) < max_examples:
        example_inputs.append(np.zeros((max_grid_size, max_grid_size, num_colors + 1), dtype=np.float32))
        example_outputs.append(np.zeros((max_grid_size, max_grid_size, num_colors + 1), dtype=np.float32))
        example_masks_in.append(np.zeros((max_grid_size, max_grid_size), dtype=np.float32))
        example_masks_out.append(np.zeros((max_grid_size, max_grid_size), dtype=np.float32))
    
    # Use first test case
    test_input = np.array(task['test'][0]['input'])
    test_output = np.array(solution[0])
    test_input_onehot, test_mask_in, _ = grid_to_onehot(test_input, num_colors, max_grid_size)
    test_output_onehot, test_mask_out, test_dims = grid_to_onehot(test_output, num_colors, max_grid_size)
    
    return {
        'example_inputs': np.array(example_inputs),
        'example_outputs': np.array(example_outputs),
        'example_masks_in': np.array(example_masks_in),
        'example_masks_out': np.array(example_masks_out),
        'test_input': test_input_onehot,
        'test_output': test_output_onehot,
        'test_mask_in': test_mask_in,
        'test_mask_out': test_mask_out,
        'test_out_dims': np.array(test_dims, dtype=np.float32)
    }

def prepare_eval_task(task, solution, num_colors=10, max_grid_size=30, max_examples=10):
    """Prepares a task for evaluation.
    
    Similar to prepare_task_data but handles all test cases instead of just the first one.
    Returns example data and list of test cases with their input/output grids.
    """
    train_examples = task['train'][:max_examples]
    
    example_inputs, example_outputs = [], []
    example_masks_in, example_masks_out = [], []
    
    for ex in train_examples:
        inp_onehot, inp_mask, _ = grid_to_onehot(np.array(ex['input']), num_colors, max_grid_size)
        out_onehot, out_mask, _ = grid_to_onehot(np.array(ex['output']), num_colors, max_grid_size)
        example_inputs.append(inp_onehot)
        example_outputs.append(out_onehot)
        example_masks_in.append(inp_mask)
        example_masks_out.append(out_mask)
    
    while len(example_inputs) < max_examples:
        example_inputs.append(np.zeros((max_grid_size, max_grid_size, num_colors + 1), dtype=np.float32))
        example_outputs.append(np.zeros((max_grid_size, max_grid_size, num_colors + 1), dtype=np.float32))
        example_masks_in.append(np.zeros((max_grid_size, max_grid_size), dtype=np.float32))
        example_masks_out.append(np.zeros((max_grid_size, max_grid_size), dtype=np.float32))
    
    test_cases = []
    for test_idx, test_ex in enumerate(task['test']):
        test_input = np.array(test_ex['input'])
        test_output = np.array(solution[test_idx])
        test_input_onehot, test_mask_in, test_in_dims = grid_to_onehot(test_input, num_colors, max_grid_size)
        test_output_onehot, test_mask_out, test_out_dims = grid_to_onehot(test_output, num_colors, max_grid_size)
        
        test_cases.append({
            'input_onehot': test_input_onehot,
            'mask_in': test_mask_in,
            'output_onehot': test_output_onehot,
            'mask_out': test_mask_out,
            'input_dims': test_in_dims,
            'output_dims': test_out_dims,
            'input_grid': test_input,
            'output_grid': test_output
        })
    
    return {
        'example_inputs': np.array(example_inputs),
        'example_outputs': np.array(example_outputs),
        'example_masks_in': np.array(example_masks_in),
        'example_masks_out': np.array(example_masks_out),
        'test_cases': test_cases
    }


# MODEL BUILDING


def build_pattern_vae(num_colors, max_grid_size, max_examples,
                     grid_embed_dim, pattern_dim, latent_dim, hidden_dim, num_heads):
    """Builds the pattern aware VAE model.
    
    Constructs the full model architecture: encodes examples into pattern context,
    encodes test input, fuses pattern with test input, applies VAE bottleneck,
    and decodes with cross attention to pattern context.

    inputs:
        num_colors: Number of colors in the grid
        max_grid_size: Maximum size of the grid
        max_examples: Maximum number of examples
        grid_embed_dim: Dimension of the grid embedding
        pattern_dim: Dimension of the pattern embedding
        latent_dim: Dimension of the latent space
        hidden_dim: Dimension of the hidden layer
        num_heads: Number of attention heads
    returns: pattern_vae, a keras model
    """
    
    # Inputs
    example_inputs = layers.Input(shape=(max_examples, max_grid_size, max_grid_size, num_colors + 1), name='example_inputs')
    example_outputs = layers.Input(shape=(max_examples, max_grid_size, max_grid_size, num_colors + 1), name='example_outputs')
    example_masks_in = layers.Input(shape=(max_examples, max_grid_size, max_grid_size), name='example_masks_in')
    example_masks_out = layers.Input(shape=(max_examples, max_grid_size, max_grid_size), name='example_masks_out')
    test_input = layers.Input(shape=(max_grid_size, max_grid_size, num_colors + 1), name='test_input')
    test_mask_in = layers.Input(shape=(max_grid_size, max_grid_size), name='test_mask_in')
    test_out_dims = layers.Input(shape=(2,), name='test_out_dims')
    
    # Encodes each example input-output pair and concatenates embeddings
    grid_encoder = GridEncoder(grid_embed_dim, name='grid_encoder')
    example_pair_embeddings = []
    for i in range(max_examples):
        inp_grid = example_inputs[:, i, :, :, :]
        out_grid = example_outputs[:, i, :, :, :]
        inp_mask = example_masks_in[:, i, :, :]
        out_mask = example_masks_out[:, i, :, :]
        inp_emb = grid_encoder(inp_grid, inp_mask)
        out_emb = grid_encoder(out_grid, out_mask)
        pair_emb = layers.Concatenate()([inp_emb, out_emb])
        example_pair_embeddings.append(pair_emb)
    
    # Stacks pair embeddings and creates mask for valid examples
    stacker = StackLayer(axis=1, name='stack_examples')
    example_pair_embeddings = stacker(example_pair_embeddings)
    
    mask_validator = MaskValidationLayer(name='mask_validator')
    example_valid_mask = mask_validator(example_masks_in)
    
    #Processes example pairs through set transformer to get pattern context
    set_transformer = SetTransformer(pattern_dim, num_heads, name='set_transformer')
    pattern_context = set_transformer(example_pair_embeddings, example_valid_mask)
    
    #Pools pattern context to single embedding
    pattern_embedding = layers.GlobalAveragePooling1D()(pattern_context)
    
    # Encodes test input using same grid encoder
    test_embedding = grid_encoder(test_input, test_mask_in)
    
    # Fuses pattern embedding with test input embedding
    fused = layers.Concatenate()([pattern_embedding, test_embedding])
    fused = layers.Dense(hidden_dim, activation='relu')(fused)
    
    # Connects test_out_dims to computation graph without affecting computation
    test_out_dims_zeros = ZeroLayer(output_dim=hidden_dim, name='zero_layer')(test_out_dims)
    fused = layers.Add()([fused, test_out_dims_zeros])
    
    # VAE bottleneck: encodes to latent parameters and samples
    z_mean = layers.Dense(latent_dim, name='z_mean')(fused)
    z_log_var = layers.Dense(latent_dim, name='z_log_var')(fused)
    sampling_layer = SamplingLayer(name='sampling')
    z = sampling_layer([z_mean, z_log_var])
    
    # Decoder with cross attention to pattern context
    decoder_input = layers.Dense(hidden_dim, activation='relu')(z)
    cross_attn_decoder = CrossAttentionDecoder(hidden_dim, num_heads, name='cross_attn_decoder')
    decoder_context = cross_attn_decoder(decoder_input, pattern_context)
    
    # Reshapes and applies convolutional layers to generate output grid
    decoder_dense = layers.Dense(max_grid_size * max_grid_size * 64, activation='relu')(decoder_context)
    decoder_reshaped = layers.Reshape((max_grid_size, max_grid_size, 64))(decoder_dense)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(decoder_reshaped)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    output_logits = layers.Conv2D(num_colors + 1, 1, padding='same', name='output_logits')(x)
    
    # Model
    model = keras.Model(
        inputs=[example_inputs, example_outputs, example_masks_in, example_masks_out, 
                test_input, test_mask_in, test_out_dims],
        outputs=[output_logits, z_mean, z_log_var],
        name='pattern_vae'
    )
    return model

# Training section

def train_model():
    """
    Trains the VAE model.
    
    Handles the entire training pipeline: loads data, prepares tasks, creates
    TensorFlow dataset, builds model, trains using custom trainer and saves results.
    
    Uses PatternVAETrainer class => implements custom loss computation
    (reconstruction + KL divergence) and tracks multiple metrics (more control than default Keras training)
    """
    print("\nLoading training data")
    training_challenges = json.load(open(TRAIN_CHALLENGES_PATH))
    training_solutions = json.load(open(TRAIN_SOLUTIONS_PATH))
    print(f"Training tasks: {len(training_challenges)}")
    
    print("\nPreparing training data")
    train_data = []
    for task_id, task in training_challenges.items():
        if task_id in training_solutions and len(task['test']) > 0:
            task_data = prepare_task_data(task, training_solutions[task_id], NUM_COLORS, MAX_GRID_SIZE, MAX_EXAMPLES)
            train_data.append(task_data)
    print(f"Prepared {len(train_data)} training tasks")
    
    # Creates TensorFlow dataset from prepared data
    def data_generator():
        """Generates training samples"""
        for data in train_data:
            yield (
                (
                    data['example_inputs'],
                    data['example_outputs'],
                    data['example_masks_in'],
                    data['example_masks_out'],
                    data['test_input'],
                    data['test_mask_in'],
                    data['test_out_dims']
                ),
                data['test_output']
            )
    
    output_signature = (
        (
            tf.TensorSpec(shape=(MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=tf.float32),
            tf.TensorSpec(shape=(MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=tf.float32),
            tf.TensorSpec(shape=(2,), dtype=tf.float32)
        ),
        tf.TensorSpec(shape=(MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=tf.float32)
    )
    
    train_dataset = tf.data.Dataset.from_generator(
        data_generator,
        output_signature=output_signature
    )
    
    # Shuffles, batches, and prefetches data for efficient training
    train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    print(f"Dataset created with {len(train_data)} samples")
    
    print("\nBuilding model")
    model = build_pattern_vae(
        NUM_COLORS, MAX_GRID_SIZE, MAX_EXAMPLES,
        GRID_EMBED_DIM, PATTERN_DIM, LATENT_DIM, HIDDEN_DIM, NUM_HEADS
    )

    # Custom training wrapper that handles VAE loss computation
    class PatternVAETrainer(keras.Model):
        def __init__(self, vae_model, beta=1.0, **kwargs):
            super().__init__(**kwargs)
            self.vae_model = vae_model
            self.beta = beta
            self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
            self.reconstruction_loss_tracker = keras.metrics.Mean(name="recon_loss")
            self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
            self.accuracy_tracker = keras.metrics.Mean(name="accuracy")
        
        @property
        def metrics(self):
            return [self.total_loss_tracker, self.reconstruction_loss_tracker,
                   self.kl_loss_tracker, self.accuracy_tracker]
        
        def train_step(self, data):
            inputs, targets = data
            with tf.GradientTape() as tape:
                output_logits, z_mean, z_log_var = self.vae_model(inputs, training=True)
                # Computes reconstruction loss (categorical crossentropy)
                recon_loss = tf.reduce_mean(
                    keras.losses.categorical_crossentropy(targets, output_logits, from_logits=True)
                )
                
                # Computes KL divergence loss
                kl_loss = -0.5 * tf.reduce_mean(
                    1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
                )
                
                # Combines losses
                total_loss = recon_loss + self.beta * kl_loss
                
                # Computes pixel accuracy
                predictions = tf.argmax(output_logits, axis=-1)
                targets_int = tf.argmax(targets, axis=-1)
                accuracy = tf.reduce_mean(tf.cast(predictions == targets_int, tf.float32))
            
            gradients = tape.gradient(total_loss, self.vae_model.trainable_weights)
            self.optimizer.apply_gradients(zip(gradients, self.vae_model.trainable_weights))
            
            self.total_loss_tracker.update_state(total_loss)
            self.reconstruction_loss_tracker.update_state(recon_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            self.accuracy_tracker.update_state(accuracy)
            
            return {
                "total_loss": self.total_loss_tracker.result(),
                "recon_loss": self.reconstruction_loss_tracker.result(),
                "kl_loss": self.kl_loss_tracker.result(),
                "accuracy": self.accuracy_tracker.result()
            }

    print("\nTraining model")
    vae_trainer = PatternVAETrainer(model, beta=BETA)
    vae_trainer.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE))

    history = vae_trainer.fit(
        train_dataset,
        epochs=EPOCHS,
        verbose=1
    )

    print("\nTraining complete!")

    # Saves model
    print(f"\nSaving model to {MODEL_SAVE_PATH}")
    model.save(MODEL_SAVE_PATH)

    # Plots training history
    print("\n Training history")
    plt.figure(figsize=(15, 4))
    plt.subplot(1, 3, 1)
    plt.plot(history.history['total_loss'])
    plt.title('Total Loss', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history.history['recon_loss'], label='Reconstruction')
    plt.plot(history.history['kl_loss'], label='KL Divergence')
    plt.title('Loss Components', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(history.history['accuracy'])
    plt.title('Pixel Accuracy', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print("\nTraining done")
    return model


# Visualization functions

def plot_grid(ax, grid, title, cmap=ARC_CMAP, add_border=True, vmin=0, vmax=9):
    """Plots a grid with formatting."""
    h, w = grid.shape
    ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title, fontweight='bold', fontsize=11, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    # Adds grid lines
    for i in range(h + 1):
        ax.axhline(i - 0.5, color='white', linewidth=0.5, alpha=0.3)
    for j in range(w + 1):
        ax.axvline(j - 0.5, color='white', linewidth=0.5, alpha=0.3)
    # Adds border if requested
    if add_border:
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

def visualize_predictions(all_results, top_n=5):
    """Visualizes top and worst predictions with error maps."""
    sorted_results = sorted(all_results, key=lambda x: x['pixel_accuracy'], reverse=True)

    # Top predictions
    fig = plt.figure(figsize=(20, 4 * top_n))
    gs = gridspec.GridSpec(top_n, 4, figure=fig, hspace=0.4, wspace=0.3)
    
    for i, result in enumerate(sorted_results[:top_n]):
        input_grid = result['input_grid']
        true_grid = result['true_grid']
        pred_grid = result['pred_grid']
        error_map = (pred_grid != true_grid).astype(int)
        
        ax1 = fig.add_subplot(gs[i, 0])
        plot_grid(ax1, input_grid, 'Input')
        ax2 = fig.add_subplot(gs[i, 1])
        plot_grid(ax2, true_grid, 'True Output')
        ax3 = fig.add_subplot(gs[i, 2])
        plot_grid(ax3, pred_grid, f'Prediction ({100*result["pixel_accuracy"]:.1f}%)')
        ax4 = fig.add_subplot(gs[i, 3])
        plot_grid(ax4, error_map, 'Error Map\n(Green=✓, Red=✗)', cmap=ERROR_CMAP, vmin=0, vmax=1)
    
    fig.suptitle(' Top Predictions', fontsize=18, fontweight='bold', y=0.995)
    plt.savefig(os.path.join(RESULTS_DIR, 'top_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Worst predictions
    fig = plt.figure(figsize=(20, 4 * top_n))
    gs = gridspec.GridSpec(top_n, 4, figure=fig, hspace=0.4, wspace=0.3)
    
    for i, result in enumerate(sorted_results[-top_n:]):
        input_grid = result['input_grid']
        true_grid = result['true_grid']
        pred_grid = result['pred_grid']
        error_map = (pred_grid != true_grid).astype(int)
        
        ax1 = fig.add_subplot(gs[i, 0])
        plot_grid(ax1, input_grid, 'Input')
        ax2 = fig.add_subplot(gs[i, 1])
        plot_grid(ax2, true_grid, 'True Output')
        ax3 = fig.add_subplot(gs[i, 2])
        plot_grid(ax3, pred_grid, f'Prediction ({100*result["pixel_accuracy"]:.1f}%)')
        ax4 = fig.add_subplot(gs[i, 3])
        plot_grid(ax4, error_map, 'Error Map\n(Green=✓, Red=✗)', cmap=ERROR_CMAP, vmin=0, vmax=1)
    
    fig.suptitle(' Worst Predictions', fontsize=18, fontweight='bold', y=0.995)
    plt.savefig(os.path.join(RESULTS_DIR, 'worst_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()

def visualize_statistics(exact_matches, pixel_accuracies, task_mean_accuracies):
    """Visualizes distribution statistics including histograms, CDF, and exact match rate."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    exact_rate = np.mean(exact_matches)
    mean_acc = np.mean(pixel_accuracies)

    # Histogram of pixel accuracies
    axes[0, 0].hist(pixel_accuracies, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].axvline(mean_acc, color='red', linestyle='--', linewidth=2, label=f'Mean: {100*mean_acc:.1f}%')
    axes[0, 0].set_xlabel('Pixel Accuracy', fontweight='bold', fontsize=12)
    axes[0, 0].set_ylabel('Count', fontweight='bold', fontsize=12)
    axes[0, 0].set_title('Distribution of Pixel Accuracies', fontweight='bold', fontsize=14)
    axes[0, 0].legend(fontsize=11)
    axes[0, 0].grid(True, alpha=0.3)

    # Cumulative distribution function
    sorted_accs = np.sort(pixel_accuracies)
    cdf = np.arange(1, len(sorted_accs) + 1) / len(sorted_accs)
    axes[0, 1].plot(sorted_accs, cdf, linewidth=2, color='darkgreen')
    axes[0, 1].set_xlabel('Pixel Accuracy', fontweight='bold', fontsize=12)
    axes[0, 1].set_ylabel('Cumulative Probability', fontweight='bold', fontsize=12)
    axes[0, 1].set_title('CDF of Pixel Accuracies', fontweight='bold', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)

    # Per-task mean accuracies
    task_means = list(task_mean_accuracies.values())
    axes[1, 0].hist(task_means, bins=30, edgecolor='black', alpha=0.7, color='coral')
    axes[1, 0].axvline(np.mean(task_means), color='red', linestyle='--', linewidth=2,
                       label=f'Mean: {100*np.mean(task_means):.1f}%')
    axes[1, 0].set_xlabel('Mean Task Accuracy', fontweight='bold', fontsize=12)
    axes[1, 0].set_ylabel('Count', fontweight='bold', fontsize=12)
    axes[1, 0].set_title('Distribution of Per-Task Mean Accuracies', fontweight='bold', fontsize=14)
    axes[1, 0].legend(fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)

    # Exact match rate bar chart
    axes[1, 1].bar(['Exact Match', 'Partial Match'], [exact_rate, 1-exact_rate],
                   color=['#2ECC40', '#FF851B'], alpha=0.7, edgecolor='black', linewidth=2)
    axes[1, 1].set_ylabel('Proportion', fontweight='bold', fontsize=12)
    axes[1, 1].set_title(f'Exact Match Rate: {100*exact_rate:.2f}%', fontweight='bold', fontsize=14)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for i, v in enumerate([exact_rate, 1-exact_rate]):
        axes[1, 1].text(i, v + 0.02, f'{100*v:.1f}%', ha='center', fontweight='bold', fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'statistics.png'), dpi=150, bbox_inches='tight')
    plt.close()

def visualize_latent_space_sampling(model, n_samples=36):
    """Generates and visualizes random samples from latent space."""
    print(f"\n Generating {n_samples} random samples from latent space...")
    generated_grids = []

    for _ in range(n_samples):
        dummy_inputs_base = [
            np.zeros((1, MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1)),
            np.zeros((1, MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1)),
            np.zeros((1, MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE)),
            np.zeros((1, MAX_EXAMPLES, MAX_GRID_SIZE, MAX_GRID_SIZE)),
            np.zeros((1, MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1)),
            np.zeros((1, MAX_GRID_SIZE, MAX_GRID_SIZE))
        ]
        # Adds test_out_dims if model expects it
        if len(model.inputs) == 7:
            dummy_inputs = dummy_inputs_base + [np.array([[10, 10]], dtype=np.float32)]
        else:
            dummy_inputs = dummy_inputs_base
        output_logits, _, _ = model(dummy_inputs, training=False)
        output_probs = tf.nn.softmax(output_logits[0]).numpy()
        grid = np.argmax(output_probs[:10, :10, :], axis=-1) - 1
        grid = np.clip(grid, 0, 9)
        generated_grids.append(grid)

    n_rows = int(np.sqrt(n_samples))
    n_cols = (n_samples + n_rows - 1) // n_rows
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 20))
    fig.suptitle(f' {n_samples} Random Samples from Latent Space', fontsize=18, fontweight='bold', y=0.995)

    for idx, (ax, grid) in enumerate(zip(axes.flat, generated_grids)):
        plot_grid(ax, grid, f'Sample {idx+1}', add_border=False)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'latent_space_sampling.png'), dpi=150, bbox_inches='tight')
    plt.close()

# Evaluation section

def evaluate_model(model=None):
    """
    Evaluates the trained model.
    
    Tests the model on evaluation data and computes metrics and creates visualizations of predictions and statistics.
    
    inputs:
        model: Trained model (if None, loads from disk)
    returns: all_results, exact_matches, pixel_accuracies
    """
    print("\nHeuristic 2: Evaluation and visualization")
    
    # Loads model if not provided
    if model is None:
        if os.path.exists(MODEL_SAVE_PATH):
            print(f"\nLoading trained model from {MODEL_SAVE_PATH}")
            # custom_objects tells Keras about our custom layer classes
            model = keras.models.load_model(MODEL_SAVE_PATH, custom_objects={
                'GridEncoder': GridEncoder,
                'StackLayer': StackLayer,
                'MaskValidationLayer': MaskValidationLayer,
                'SetTransformer': SetTransformer,
                'CrossAttentionDecoder': CrossAttentionDecoder,
                'SamplingLayer': SamplingLayer
            })
        else:
            raise FileNotFoundError(f"Model not found at {MODEL_SAVE_PATH}. Please train the model first.")
    
    print("\nLoading evaluation data")
    eval_challenges = json.load(open(EVAL_CHALLENGES_PATH))
    eval_solutions = json.load(open(EVAL_SOLUTIONS_PATH))
    print(f"Evaluation tasks: {len(eval_challenges)}")
    
    print("\nPreparing evaluation tasks")
    eval_data = []
    for task_id, task in eval_challenges.items():
        if task_id in eval_solutions and len(task['test']) > 0:
            task_data = prepare_eval_task(task, eval_solutions[task_id], NUM_COLORS, MAX_GRID_SIZE, MAX_EXAMPLES)
            task_data['task_id'] = task_id
            eval_data.append(task_data)
    
    total_test_cases = sum(len(task['test_cases']) for task in eval_data)
    print(f"Prepared {len(eval_data)} tasks with {total_test_cases} total test cases")
    
    print("\nRunning predictions")
    all_results = []
    exact_matches = []
    pixel_accuracies = []
    
    for task_idx, task_data in enumerate(eval_data):
        if (task_idx + 1) % 50 == 0:
            print(f"   Processed {task_idx + 1}/{len(eval_data)} tasks...")
        
        task_id = task_data['task_id']
        for test_idx, test_case in enumerate(task_data['test_cases']):
            # Checks if model expects test_out_dims
            if len(model.inputs) == 7:
                model_input = [
                    np.expand_dims(task_data['example_inputs'], 0),
                    np.expand_dims(task_data['example_outputs'], 0),
                    np.expand_dims(task_data['example_masks_in'], 0),
                    np.expand_dims(task_data['example_masks_out'], 0),
                    np.expand_dims(test_case['input_onehot'], 0),
                    np.expand_dims(test_case['mask_in'], 0),
                    np.expand_dims(np.array(test_case['output_dims'], dtype=np.float32), 0)
                ]
            else:
                model_input = [
                    np.expand_dims(task_data['example_inputs'], 0),
                    np.expand_dims(task_data['example_outputs'], 0),
                    np.expand_dims(task_data['example_masks_in'], 0),
                    np.expand_dims(task_data['example_masks_out'], 0),
                    np.expand_dims(test_case['input_onehot'], 0),
                    np.expand_dims(test_case['mask_in'], 0)
                ]
            
            output_logits, _, _ = model(model_input, training=False)
            output_onehot = tf.nn.softmax(output_logits[0]).numpy()
            pred_grid = onehot_to_grid(output_onehot, test_case['output_dims'], NUM_COLORS)
            true_grid = test_case['output_grid']
            
            exact_match = np.array_equal(pred_grid, true_grid)
            pixel_accuracy = np.mean(pred_grid == true_grid)
            
            exact_matches.append(exact_match)
            pixel_accuracies.append(pixel_accuracy)
            all_results.append({
                'task_id': task_id,
                'test_idx': test_idx,
                'exact_match': bool(exact_match),
                'pixel_accuracy': float(pixel_accuracy),
                'input_grid': test_case['input_grid'],
                'true_grid': true_grid,
                'pred_grid': pred_grid
            })
    
    
    # Computes statistics
    print("\nEvaluation Summary")
    
    exact_rate = np.mean(exact_matches)
    mean_acc = np.mean(pixel_accuracies)
    
    print(f"\n Overall Results:")
    print(f"   Total Test Cases: {len(all_results)}")
    print(f"   Exact Matches: {sum(exact_matches)} ({100*exact_rate:.2f}%)")
    print(f"\n Pixel-Level Accuracy:")
    print(f"   Mean: {100*mean_acc:.2f}%")
    print(f"   Median: {100*np.median(pixel_accuracies):.2f}%")
    print(f"   Std Dev: {100*np.std(pixel_accuracies):.2f}%")
    
    # Computes per-task statistics
    task_accuracies = {}
    for result in all_results:
        task_id = result['task_id']
        if task_id not in task_accuracies:
            task_accuracies[task_id] = []
        task_accuracies[task_id].append(result['pixel_accuracy'])
    
    task_mean_accuracies = {k: np.mean(v) for k, v in task_accuracies.items()}
    
    print(f"\n Per-Task Statistics:")
    print(f"   Tasks with >50% accuracy: {sum(1 for v in task_mean_accuracies.values() if v > 0.5)}")
    print(f"   Tasks with >80% accuracy: {sum(1 for v in task_mean_accuracies.values() if v > 0.8)}")
    print(f"   Tasks with perfect prediction: {sum(1 for v in task_mean_accuracies.values() if v == 1.0)}")
    
    # Creates visualizations
    print("\nCreating visualizations...")
    visualize_predictions(all_results, top_n=5)
    visualize_statistics(exact_matches, pixel_accuracies, task_mean_accuracies)
    visualize_latent_space_sampling(model, n_samples=36)
    
    print(f"Results saved to {RESULTS_DIR}/")
    
    return all_results, exact_matches, pixel_accuracies



# MAIN EXECUTION

if __name__ == "__main__":
    import sys
    
    # Check if model exists
    model_exists = os.path.exists(MODEL_SAVE_PATH)
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    else:
        # Default behavior: don't retrain, suggest using stat_heur_2.py
        if model_exists:
            print(f"\nModel found at {MODEL_SAVE_PATH}")
            print("For statistics and evaluation, use: python stat_heur_2.py")
            print("To retrain the model, use: python heuristic_2.py train")
            print("\nExiting. Use 'python heuristic_2.py train' to retrain.")
            sys.exit(0)
        else:
            mode = 'train_eval'
            print("\nNo model found - will train and evaluate")
    
    if mode == 'train' or mode == 'train_eval':
        print("\nStarting training...")
        model = train_model()
        if mode == 'train_eval':
            print("\nStarting evaluation...")
            evaluate_model(model)
    elif mode == 'eval':
        print("\nFor comprehensive statistics, use: python stat_heur_2.py")
        print("\nStarting evaluation (statistics only, no training)...")
        evaluate_model()
    else:
        print(f"Unknown mode: {mode}. Use 'train', 'eval', or 'train_eval'")
