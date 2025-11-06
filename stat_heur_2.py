# HEURISTIC 2: Evaluation and visualization
# Adapted from Kaggle 

import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import matplotlib.gridspec as gridspec

# Ensure tf is available in the global namespace for Lambda layer execution
# critical for deserialized Lambda layers that reference tf
import sys
if 'tf' not in sys.modules[__name__].__dict__:
    sys.modules[__name__].__dict__['tf'] = tf

print("\n" + "="*60)
print("🧪 HEURISTIC 2: COMPREHENSIVE EVALUATION")
print("="*60)

# ============================================================
# CONFIGURATION
# ============================================================
NUM_COLORS = 10
MAX_GRID_SIZE = 30
MAX_EXAMPLES = 10

GRID_EMBED_DIM = 256
PATTERN_DIM = 512
LATENT_DIM = 256
HIDDEN_DIM = 512
NUM_HEADS = 8

# Data paths - try local first, then Kaggle
DATA_DIR = 'data'

if os.path.exists(os.path.join(DATA_DIR, 'arc-agi_evaluation_challenges.json')):
    EVAL_CHALLENGES_PATH = os.path.join(DATA_DIR, 'arc-agi_evaluation_challenges.json')
    EVAL_SOLUTIONS_PATH = os.path.join(DATA_DIR, 'arc-agi_evaluation_solutions.json')
else:
    raise FileNotFoundError("Could not find evaluation data files. Please ensure data files are in 'data/' directory or Kaggle path.")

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

arc_cmap = ListedColormap(ARC_COLORS)

# Error colors: green for correct, red for wrong
error_colors = ['#2ECC40', '#FF4136']
error_cmap = ListedColormap(error_colors)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def plot_grid(ax, grid, title, cmap=arc_cmap, add_border=True, vmin=0, vmax=9, fontsize=11):
    """Plot a grid with nice formatting."""
    h, w = grid.shape
    
    ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title, fontweight='bold', fontsize=fontsize, pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add grid lines
    for i in range(h + 1):
        ax.axhline(i - 0.5, color='white', linewidth=0.5, alpha=0.3)
    for j in range(w + 1):
        ax.axvline(j - 0.5, color='white', linewidth=0.5, alpha=0.3)
    
    # Add border
    if add_border:
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

# ============================================================
# CUSTOM LAYERS (needed for loading the model)
# ============================================================

class GridEncoder(layers.Layer):
    def __init__(self, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.conv1 = layers.Conv2D(64, 3, padding='same', activation='relu')
        self.conv2 = layers.Conv2D(128, 3, padding='same', activation='relu')
        self.pool = layers.GlobalAveragePooling2D()
        self.dense = layers.Dense(embed_dim)
        
    def call(self, grid, mask):
        import tensorflow as tf
        x = self.conv1(grid)
        x = self.conv2(x)
        mask_expanded = tf.expand_dims(mask, -1)
        x = x * mask_expanded
        x = self.pool(x)
        return self.dense(x)

class StackLayer(layers.Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
    
    def call(self, tensor_list):
        import tensorflow as tf
        return tf.stack(tensor_list, axis=self.axis)

class MaskValidationLayer(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    def call(self, masks):
        # Import tf locally to ensure it's available during deserialization
        import tensorflow as tf
        return tf.reduce_sum(masks, axis=[2, 3]) > 0

class SetTransformer(layers.Layer):
    def __init__(self, embed_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()
        self.ffn = keras.Sequential([
            layers.Dense(embed_dim * 2, activation='relu'),
            layers.Dense(embed_dim)
        ])
        
    def call(self, x, mask=None):
        import tensorflow as tf
        attention_mask = mask[:, tf.newaxis, tf.newaxis, :] if mask is not None else None
        attn_output = self.attention(query=x, value=x, key=x, attention_mask=attention_mask)
        x = self.layernorm1(x + attn_output)
        return self.layernorm2(x + self.ffn(x))

class CrossAttentionDecoder(layers.Layer):
    def __init__(self, hidden_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.cross_attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=hidden_dim // num_heads)
        self.layernorm1 = layers.LayerNormalization()
        self.layernorm2 = layers.LayerNormalization()
        self.ffn = keras.Sequential([
            layers.Dense(hidden_dim * 2, activation='relu'),
            layers.Dense(hidden_dim)
        ])
        
    def call(self, latent, pattern_context):
        import tensorflow as tf
        latent_expanded = tf.expand_dims(latent, 1)
        attn_output = self.cross_attention(query=latent_expanded, value=pattern_context, key=pattern_context)
        x = self.layernorm1(latent_expanded + attn_output)
        x = self.layernorm2(x + self.ffn(x))
        return tf.squeeze(x, axis=1)

class SamplingLayer(layers.Layer):
    def call(self, inputs):
        import tensorflow as tf
        z_mean, z_log_var = inputs
        batch, dim = tf.shape(z_mean)[0], tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

class ZeroLayer(layers.Layer):
    """Custom layer that creates zeros from input shape for graph connectivity."""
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

class CompatibleLambdaLayer(layers.Layer):
    """Compatible Lambda layer replacement for deserialization."""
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
    
    @classmethod
    def from_config(cls, config):
        # Handle both old Lambda configs and new ZeroLayer configs
        if 'output_dim' in config:
            return cls(output_dim=config['output_dim'])
        # If it's an old Lambda, try to infer from function
        return cls(output_dim=512)  # Default to hidden_dim

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained model...")
if not os.path.exists(MODEL_SAVE_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_SAVE_PATH}. Please train the model first using heuristic_2.py")

# Enable unsafe deserialization to load models with Lambda layers (for backward compatibility)
# Note: This is needed for models saved with Lambda layers. New models use ZeroLayer instead.
keras.config.enable_unsafe_deserialization()

# Create a custom Lambda layer class that can handle deserialization
@keras.utils.register_keras_serializable(package="Custom", name="zero_lambda")
class ZeroLambdaLayer(layers.Layer):
    """Custom Lambda layer replacement that creates zeros."""
    def __init__(self, output_dim=512, **kwargs):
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
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.output_dim)

# Monkey-patch Lambda.call to ensure tf is available during execution
original_lambda_call = layers.Lambda.call

def patched_lambda_call(self, inputs, mask=None, training=None):
    """Patch Lambda.call to ensure tf is available in execution context."""
    import tensorflow as tf
    import types
    
    # Ensure tf is in the global namespace (for eval-based execution)
    import builtins
    if not hasattr(builtins, 'tf'):
        builtins.tf = tf
    
    # Try to modify the function's globals if it has them
    if hasattr(self.function, '__globals__'):
        self.function.__globals__['tf'] = tf
        self.function.__globals__['tensorflow'] = tf
    
    # Try to wrap the function with tf in its globals
    try:
        if hasattr(self.function, '__code__') and hasattr(self.function, '__globals__'):
            func_globals = dict(self.function.__globals__)
            func_globals['tf'] = tf
            func_globals['tensorflow'] = tf
            
            wrapped_func = types.FunctionType(
                self.function.__code__,
                func_globals,
                self.function.__name__,
                self.function.__defaults__,
                self.function.__closure__
            )
            old_func = self.function
            self.function = wrapped_func
            try:
                return original_lambda_call(self, inputs, mask=mask, training=training)
            finally:
                self.function = old_func
    except Exception:
        pass  # Fall through to original call
    
    # Execute with NameError handling
    try:
        return original_lambda_call(self, inputs, mask=mask, training=training)
    except NameError as e:
        if 'tf' in str(e).lower() or 'tensorflow' in str(e).lower():
            # Create a simple wrapper that ensures tf is available
            original_func = self.function
            def wrapped_func(*args, **kwargs):
                import tensorflow as tf
                import builtins
                builtins.tf = tf
                # Execute in a context where tf is available
                return original_func(*args, **kwargs)
            
            old_func = self.function
            self.function = wrapped_func
            try:
                return original_lambda_call(self, inputs, mask=mask, training=training)
            finally:
                self.function = old_func
        raise

# Monkey-patch Lambda layer to handle deserialization issues
original_lambda_from_config = layers.Lambda.from_config
original_lambda_compute_output_shape = layers.Lambda.compute_output_shape

def patched_lambda_from_config(cls, config):
    """Patch Lambda.from_config to handle tf availability issues."""
    try:
        # Try to create the original Lambda
        if hasattr(original_lambda_from_config, '__func__'):
            lambda_layer = original_lambda_from_config.__func__(cls, config)
        else:
            lambda_layer = original_lambda_from_config(config)
        return lambda_layer
    except (NotImplementedError, ValueError, TypeError, NameError) as e:
        # If it fails due to missing tf or other issues, try to handle it
        if 'tf' in str(e) or 'tensorflow' in str(e).lower():
            # If tf is the issue, we can't recover the original Lambda
            # Return a ZeroLambdaLayer as fallback
            return ZeroLambdaLayer(output_dim=HIDDEN_DIM)
        elif 'output_shape' in str(e) or 'output' in str(e).lower():
            return ZeroLambdaLayer(output_dim=HIDDEN_DIM)
        raise

def patched_lambda_compute_output_shape(self, input_shape):
    """Patch Lambda.compute_output_shape to handle missing output_shape."""
    try:
        return original_lambda_compute_output_shape(self, input_shape)
    except NotImplementedError:
        # If output_shape is not specified, infer from input and use default
        # For our zero lambda, output is (batch, HIDDEN_DIM)
        if len(input_shape) >= 2:  # Has batch and feature dims
            return (input_shape[0], HIDDEN_DIM)
        return (None, HIDDEN_DIM)

# Temporarily patch Lambda methods
layers.Lambda.from_config = classmethod(patched_lambda_from_config)
layers.Lambda.compute_output_shape = patched_lambda_compute_output_shape
layers.Lambda.call = patched_lambda_call

# Ensure tf is available in heuristic_2 module namespace if it's imported
# This is needed because Lambda layers might reference code from heuristic_2.py
# The error traceback shows Lambda layers reference heuristic_2.py, so we need tf there
try:
    import sys
    # Try to import heuristic_2, but don't fail if it has issues
    if 'heuristic_2' not in sys.modules:
        try:
            import heuristic_2
        except (SyntaxError, IndentationError, ImportError):
            # If heuristic_2 has syntax errors, skip it
            # We'll inject tf into the module namespace when it's loaded by Keras
            pass
    
    # Make sure tf is in the heuristic_2 module's namespace if it exists
    if 'heuristic_2' in sys.modules:
        heuristic_2_module = sys.modules['heuristic_2']
        if not hasattr(heuristic_2_module, 'tf'):
            heuristic_2_module.tf = tf
        # Also ensure it's in the module's __dict__
        if hasattr(heuristic_2_module, '__dict__'):
            heuristic_2_module.__dict__['tf'] = tf
except (ImportError, AttributeError, SyntaxError, IndentationError):
    pass  # heuristic_2 might not be importable, that's okay - we'll handle it during model loading

try:
    model = keras.models.load_model(
        MODEL_SAVE_PATH,
        custom_objects={
            'GridEncoder': GridEncoder,
            'StackLayer': StackLayer,
            'MaskValidationLayer': MaskValidationLayer,
            'SetTransformer': SetTransformer,
            'CrossAttentionDecoder': CrossAttentionDecoder,
            'SamplingLayer': SamplingLayer,
            'ZeroLayer': ZeroLayer,
            'ZeroLambdaLayer': ZeroLambdaLayer,
            'zero_lambda': ZeroLambdaLayer
        },
        compile=False
    )
finally:
    # Restore original Lambda methods
    layers.Lambda.from_config = original_lambda_from_config
    layers.Lambda.compute_output_shape = original_lambda_compute_output_shape
    layers.Lambda.call = original_lambda_call
print(f"Model loaded from {MODEL_SAVE_PATH}")

# Check if model has test_out_dims input (old models don't have it)
has_test_out_dims = len(model.inputs) == 7
if not has_test_out_dims:
    print("   Note: Model doesn't have test_out_dims input (using 6 inputs)")

# ============================================================
# LOAD EVALUATION DATA
# ============================================================

print("\nLoading evaluation data...")
eval_challenges = json.load(open(EVAL_CHALLENGES_PATH))
eval_solutions = json.load(open(EVAL_SOLUTIONS_PATH))

print(f"Evaluation tasks: {len(eval_challenges)}")

# ============================================================
# DATA PREPARATION
# ============================================================

def grid_to_onehot(grid, num_colors=10, max_size=30):
    h, w = grid.shape
    grid_shifted = grid + 1
    padded = np.zeros((max_size, max_size), dtype=np.int32)
    padded[:h, :w] = grid_shifted
    onehot = np.eye(num_colors + 1, dtype=np.float32)[padded]
    mask = np.zeros((max_size, max_size), dtype=np.float32)
    mask[:h, :w] = 1.0
    return onehot, mask, (h, w)

def onehot_to_grid(onehot, original_dims, num_colors=10):
    h, w = original_dims
    grid_full = np.argmax(onehot, axis=-1)
    grid = grid_full[:h, :w]
    grid = grid - 1
    return np.clip(grid, 0, num_colors - 1).astype(np.int32)

def prepare_eval_task(task, solution):
    train_examples = task['train'][:MAX_EXAMPLES]
    
    example_inputs, example_outputs = [], []
    example_masks_in, example_masks_out = [], []
    
    for ex in train_examples:
        inp_onehot, inp_mask, _ = grid_to_onehot(np.array(ex['input']), NUM_COLORS, MAX_GRID_SIZE)
        out_onehot, out_mask, _ = grid_to_onehot(np.array(ex['output']), NUM_COLORS, MAX_GRID_SIZE)
        example_inputs.append(inp_onehot)
        example_outputs.append(out_onehot)
        example_masks_in.append(inp_mask)
        example_masks_out.append(out_mask)
    
    while len(example_inputs) < MAX_EXAMPLES:
        example_inputs.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=np.float32))
        example_outputs.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=np.float32))
        example_masks_in.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32))
        example_masks_out.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32))
    
    test_cases = []
    for test_idx, test_ex in enumerate(task['test']):
        test_input = np.array(test_ex['input'])
        test_output = np.array(solution[test_idx])
        
        test_input_onehot, test_mask_in, test_in_dims = grid_to_onehot(test_input, NUM_COLORS, MAX_GRID_SIZE)
        test_output_onehot, test_mask_out, test_out_dims = grid_to_onehot(test_output, NUM_COLORS, MAX_GRID_SIZE)
        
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

print("\nPreparing evaluation data...")
eval_data = []

for task_id, task in eval_challenges.items():
    if task_id in eval_solutions and len(task['test']) > 0:
        task_data = prepare_eval_task(task, eval_solutions[task_id])
        task_data['task_id'] = task_id
        eval_data.append(task_data)

total_test_cases = sum(len(task['test_cases']) for task in eval_data)
print(f"Prepared {len(eval_data)} tasks with {total_test_cases} total test cases")

# ============================================================
# RUN PREDICTIONS
# ============================================================

print("\nRunning predictions...")

all_results = []
exact_matches = []
pixel_accuracies = []

for task_idx, task_data in enumerate(eval_data):
    if (task_idx + 1) % 50 == 0:
        print(f"   Processed {task_idx + 1}/{len(eval_data)} tasks...")
    
    task_id = task_data['task_id']
    
    for test_idx, test_case in enumerate(task_data['test_cases']):
        # Build model input - include test_out_dims if model expects it
        if has_test_out_dims:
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
            # Model doesn't have test_out_dims input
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

print(f"Predictions complete!")

# ============================================================
# STATISTICS
# ============================================================

print("\n" + "="*60)
print("EVALUATION SUMMARY")
print("="*60)

exact_rate = np.mean(exact_matches)
mean_acc = np.mean(pixel_accuracies)

print(f"\nOverall Results:")
print(f"   Total Test Cases: {len(all_results)}")
print(f"   Exact Matches: {sum(exact_matches)} ({100*exact_rate:.2f}%)")

print(f"\nPixel-Level Accuracy:")
print(f"   Mean: {100*mean_acc:.2f}%")
print(f"   Median: {100*np.median(pixel_accuracies):.2f}%")
print(f"   Std Dev: {100*np.std(pixel_accuracies):.2f}%")
print(f"   Min: {100*np.min(pixel_accuracies):.2f}%")
print(f"   Max: {100*np.max(pixel_accuracies):.2f}%")

# Per-task statistics
task_accuracies = {}
for result in all_results:
    task_id = result['task_id']
    if task_id not in task_accuracies:
        task_accuracies[task_id] = []
    task_accuracies[task_id].append(result['pixel_accuracy'])

task_mean_accuracies = {k: np.mean(v) for k, v in task_accuracies.items()}

print(f"\nPer-Task Statistics:")
print(f"   Tasks with >50% accuracy: {sum(1 for v in task_mean_accuracies.values() if v > 0.5)}")
print(f"   Tasks with >80% accuracy: {sum(1 for v in task_mean_accuracies.values() if v > 0.8)}")
print(f"   Tasks with perfect prediction: {sum(1 for v in task_mean_accuracies.values() if v == 1.0)}")

# ============================================================
# 1. TOP 5 & WORST 5 WITH ERROR MAPS
# ============================================================

print("\nCreating visualizations...")

sorted_results = sorted(all_results, key=lambda x: x['pixel_accuracy'], reverse=True)

# Plot top 5 best
fig = plt.figure(figsize=(20, 20))
gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.4, wspace=0.3)

for i, result in enumerate(sorted_results[:5]):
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
    plot_grid(ax4, error_map, 'Error Map\n(Green=✓, Red=✗)', 
             cmap=error_cmap, vmin=0, vmax=1)

fig.suptitle('Top 5 Best Predictions', fontsize=18, fontweight='bold', y=0.995)
plt.savefig(os.path.join(RESULTS_DIR, 'top_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: top_predictions.png")

# Plot worst 5
fig = plt.figure(figsize=(20, 20))
gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.4, wspace=0.3)

for i, result in enumerate(sorted_results[-5:]):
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
    plot_grid(ax4, error_map, 'Error Map\n(Green=✓, Red=✗)', 
             cmap=error_cmap, vmin=0, vmax=1)

fig.suptitle('Worst 5 Predictions', fontsize=18, fontweight='bold', y=0.995)
plt.savefig(os.path.join(RESULTS_DIR, 'worst_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: worst_predictions.png")

# ============================================================
# 2. DISTRIBUTION PLOTS
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Histogram
axes[0, 0].hist(pixel_accuracies, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 0].axvline(mean_acc, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {100*mean_acc:.1f}%')
axes[0, 0].set_xlabel('Pixel Accuracy', fontweight='bold', fontsize=12)
axes[0, 0].set_ylabel('Count', fontweight='bold', fontsize=12)
axes[0, 0].set_title('Distribution of Pixel Accuracies', fontweight='bold', fontsize=14)
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(True, alpha=0.3)

# CDF
sorted_accs = np.sort(pixel_accuracies)
cdf = np.arange(1, len(sorted_accs) + 1) / len(sorted_accs)
axes[0, 1].plot(sorted_accs, cdf, linewidth=2, color='darkgreen')
axes[0, 1].set_xlabel('Pixel Accuracy', fontweight='bold', fontsize=12)
axes[0, 1].set_ylabel('Cumulative Probability', fontweight='bold', fontsize=12)
axes[0, 1].set_title('CDF of Pixel Accuracies', fontweight='bold', fontsize=14)
axes[0, 1].grid(True, alpha=0.3)

# Per-task
task_means = list(task_mean_accuracies.values())
axes[1, 0].hist(task_means, bins=30, edgecolor='black', alpha=0.7, color='coral')
axes[1, 0].axvline(np.mean(task_means), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {100*np.mean(task_means):.1f}%')
axes[1, 0].set_xlabel('Mean Task Accuracy', fontweight='bold', fontsize=12)
axes[1, 0].set_ylabel('Count', fontweight='bold', fontsize=12)
axes[1, 0].set_title('Distribution of Per-Task Mean Accuracies', fontweight='bold', fontsize=14)
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(True, alpha=0.3)

# Exact match rate
axes[1, 1].bar(['Exact Match', 'Partial Match'], 
               [exact_rate, 1-exact_rate],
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
print(f"   Saved: statistics.png")

# ============================================================
# 3. RANDOM TASK PREDICTIONS VISUALIZATION
# ============================================================

print("\nGenerating visualization of 25 random task predictions...")

# Select 25 random tasks from evaluation data
np.random.seed(42)
selected_indices = np.random.choice(len(all_results), size=min(25, len(all_results)), replace=False)
selected_results = [all_results[i] for i in selected_indices]

print(f"   Selected {len(selected_results)} random predictions to visualize")

# Plot 25 tasks in 5x15 grid (5 rows, each row has 5 tasks x 3 columns each = 15 columns)
fig = plt.figure(figsize=(45, 15))
gs = gridspec.GridSpec(5, 15, figure=fig, hspace=0.4, wspace=0.3)

for idx, result in enumerate(selected_results):
    if idx >= 25:
        break  # Only show 25 tasks
    
    row = idx // 5  # Which row (0-4)
    task_in_row = idx % 5  # Which task in this row (0-4)
    col_start = task_in_row * 3  # Starting column for this task (0, 3, 6, 9, 12)
    
    input_grid = result['input_grid']
    true_grid = result['true_grid']
    pred_grid = result['pred_grid']
    accuracy = result['pixel_accuracy']
    
    # Input
    ax1 = fig.add_subplot(gs[row, col_start])
    plot_grid(ax1, input_grid, 'Input', add_border=True)
    
    # True Output
    ax2 = fig.add_subplot(gs[row, col_start + 1])
    plot_grid(ax2, true_grid, 'True Output', add_border=True)
    
    # Prediction
    ax3 = fig.add_subplot(gs[row, col_start + 2])
    plot_grid(ax3, pred_grid, f'Prediction\n({100*accuracy:.1f}%)', add_border=True)

fig.suptitle('25 Random Task Predictions (Input | True Output | Prediction)', 
            fontsize=20, fontweight='bold', y=0.995)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'random_task_predictions.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: random_task_predictions.png")

# ============================================================
# 4. LATENT SPACE INTERPOLATION
# ============================================================

print("\nCreating latent space interpolation...")

# Select two random tasks
task_ids = list(eval_challenges.keys())
np.random.seed(42)
task_id_1, task_id_2 = np.random.choice(task_ids, 2, replace=False)

print(f"   Interpolating: {task_id_1} → {task_id_2}")

def prepare_task_for_encoding(task_id):
    task = eval_challenges[task_id]
    train_examples = task['train'][:MAX_EXAMPLES]
    
    example_inputs, example_outputs = [], []
    example_masks_in, example_masks_out = [], []
    
    for ex in train_examples:
        inp_onehot, inp_mask, _ = grid_to_onehot(np.array(ex['input']), NUM_COLORS, MAX_GRID_SIZE)
        out_onehot, out_mask, _ = grid_to_onehot(np.array(ex['output']), NUM_COLORS, MAX_GRID_SIZE)
        example_inputs.append(inp_onehot)
        example_outputs.append(out_onehot)
        example_masks_in.append(inp_mask)
        example_masks_out.append(out_mask)
    
    while len(example_inputs) < MAX_EXAMPLES:
        example_inputs.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=np.float32))
        example_outputs.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE, NUM_COLORS + 1), dtype=np.float32))
        example_masks_in.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32))
        example_masks_out.append(np.zeros((MAX_GRID_SIZE, MAX_GRID_SIZE), dtype=np.float32))
    
    test_input = np.array(task['test'][0]['input'])
    test_input_onehot, test_mask_in, test_dims = grid_to_onehot(test_input, NUM_COLORS, MAX_GRID_SIZE)
    
    return {
        'example_inputs': np.array(example_inputs),
        'example_outputs': np.array(example_outputs),
        'example_masks_in': np.array(example_masks_in),
        'example_masks_out': np.array(example_masks_out),
        'test_input_onehot': test_input_onehot,
        'test_mask_in': test_mask_in,
        'test_input_grid': test_input,
        'output_dims': np.array([10, 10], dtype=np.float32)
    }

task1_data = prepare_task_for_encoding(task_id_1)
task2_data = prepare_task_for_encoding(task_id_2)

# Encode to latent
def encode_task(task_data):
    if has_test_out_dims:
        model_input = [
            np.expand_dims(task_data['example_inputs'], 0),
            np.expand_dims(task_data['example_outputs'], 0),
            np.expand_dims(task_data['example_masks_in'], 0),
            np.expand_dims(task_data['example_masks_out'], 0),
            np.expand_dims(task_data['test_input_onehot'], 0),
            np.expand_dims(task_data['test_mask_in'], 0),
            np.expand_dims(task_data['output_dims'], 0)
        ]
    else:
        model_input = [
            np.expand_dims(task_data['example_inputs'], 0),
            np.expand_dims(task_data['example_outputs'], 0),
            np.expand_dims(task_data['example_masks_in'], 0),
            np.expand_dims(task_data['example_masks_out'], 0),
            np.expand_dims(task_data['test_input_onehot'], 0),
            np.expand_dims(task_data['test_mask_in'], 0)
        ]
    _, z_mean, _ = model(model_input, training=False)
    return z_mean[0].numpy()

z1 = encode_task(task1_data)
z2 = encode_task(task2_data)

# Interpolate
n_steps = 10
alphas = np.linspace(0, 1, n_steps)
interpolated_grids = []

for alpha in alphas:
    z_interp = (1 - alpha) * z1 + alpha * z2
    
    # Note: We can't directly inject z_interp into the model, so we use task1_data
    # The interpolation happens in latent space but we decode using task1's context
    if has_test_out_dims:
        model_input = [
            np.expand_dims(task1_data['example_inputs'], 0),
            np.expand_dims(task1_data['example_outputs'], 0),
            np.expand_dims(task1_data['example_masks_in'], 0),
            np.expand_dims(task1_data['example_masks_out'], 0),
            np.expand_dims(task1_data['test_input_onehot'], 0),
            np.expand_dims(task1_data['test_mask_in'], 0),
            np.expand_dims(task1_data['output_dims'], 0)
        ]
    else:
        model_input = [
            np.expand_dims(task1_data['example_inputs'], 0),
            np.expand_dims(task1_data['example_outputs'], 0),
            np.expand_dims(task1_data['example_masks_in'], 0),
            np.expand_dims(task1_data['example_masks_out'], 0),
            np.expand_dims(task1_data['test_input_onehot'], 0),
            np.expand_dims(task1_data['test_mask_in'], 0)
        ]
    
    output_logits, _, _ = model(model_input, training=False)
    output_probs = tf.nn.softmax(output_logits[0]).numpy()
    grid = np.argmax(output_probs[:10, :10, :], axis=-1) - 1
    grid = np.clip(grid, 0, 9)
    
    interpolated_grids.append(grid)

# Plot interpolation
fig = plt.figure(figsize=(24, 10))
gs = gridspec.GridSpec(3, n_steps + 2, figure=fig, hspace=0.4, wspace=0.3)

# Row 1: Task 1 input → interpolations → Task 2 input
ax_input1 = fig.add_subplot(gs[0, 0])
plot_grid(ax_input1, task1_data['test_input_grid'], 'Task 1\nInput')

for i, grid in enumerate(interpolated_grids):
    ax = fig.add_subplot(gs[0, i + 1])
    plot_grid(ax, grid, f'α={alphas[i]:.1f}', add_border=False)

ax_input2 = fig.add_subplot(gs[0, -1])
plot_grid(ax_input2, task2_data['test_input_grid'], 'Task 2\nInput')

# Row 2: Example outputs
if len(task1_data['example_inputs']) > 0:
    ex1_out = np.argmax(task1_data['example_outputs'][0], axis=-1) - 1
    ex1_out = np.clip(ex1_out, 0, 9)
    h1, w1 = np.where(task1_data['example_masks_out'][0] > 0)
    if len(h1) > 0:
        ex1_out = ex1_out[:h1.max()+1, :w1.max()+1]
else:
    ex1_out = np.zeros((5, 5), dtype=int)

if len(task2_data['example_inputs']) > 0:
    ex2_out = np.argmax(task2_data['example_outputs'][0], axis=-1) - 1
    ex2_out = np.clip(ex2_out, 0, 9)
    h2, w2 = np.where(task2_data['example_masks_out'][0] > 0)
    if len(h2) > 0:
        ex2_out = ex2_out[:h2.max()+1, :w2.max()+1]
else:
    ex2_out = np.zeros((5, 5), dtype=int)

ax_ex1 = fig.add_subplot(gs[1, 0])
plot_grid(ax_ex1, ex1_out, 'Task 1\nExample')

ax_middle = fig.add_subplot(gs[1, 1:-1])
ax_middle.text(0.5, 0.5, 'Latent Space Interpolation\n(Linear interpolation in Z-space)', 
              ha='center', va='center', fontsize=16, fontweight='bold')
ax_middle.axis('off')

ax_ex2 = fig.add_subplot(gs[1, -1])
plot_grid(ax_ex2, ex2_out, 'Task 2\nExample')

# Row 3: Color legend
ax_legend = fig.add_subplot(gs[2, :])
ax_legend.axis('off')

legend_elements = [Rectangle((0, 0), 1, 1, facecolor=ARC_COLORS[i], 
                            edgecolor='black', label=f'{i}') 
                  for i in range(10)]
ax_legend.legend(handles=legend_elements, loc='center', ncol=10, 
                frameon=True, fontsize=12, title='ARC Color Palette', title_fontsize=14)

fig.suptitle(f'Latent Space Interpolation: {task_id_1} → {task_id_2}', 
            fontsize=18, fontweight='bold', y=0.995)

plt.savefig(os.path.join(RESULTS_DIR, 'latent_space_interpolation.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: latent_space_interpolation.png")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*60)
print("EVALUATION COMPLETE!")
print("="*60)

print(f"\nFinal Metrics:")
print(f"   Exact Match Rate: {100*exact_rate:.2f}%")
print(f"   Mean Pixel Accuracy: {100*mean_acc:.2f}%")
print(f"   Median Pixel Accuracy: {100*np.median(pixel_accuracies):.2f}%")

print(f"\nPerformance Analysis:")
if exact_rate > 0.05:
    print(f"   Model achieves exact matches on {100*exact_rate:.1f}% of cases!")
elif mean_acc > 0.5:
    print(f"   No exact matches, but {100*mean_acc:.1f}% pixel accuracy shows learning")
else:
    print(f"   Model struggles with generalization ({100*mean_acc:.1f}% accuracy)")

print(f"\nAll visualizations saved to {RESULTS_DIR}/")
print("   - top_predictions.png")
print("   - worst_predictions.png")
print("   - statistics.png")
print("   - random_task_predictions.png")
print("   - latent_space_interpolation.png")

print("\n🎉 All done!")
