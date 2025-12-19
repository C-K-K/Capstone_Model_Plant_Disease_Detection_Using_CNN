import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.001
CHECKPOINT_DIR = "checkpoints"

# Dataset paths
TRAIN_DIR = r"plant dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
VALID_DIR = r"plant dataset\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\valid"

def create_model(num_classes):
    """
    Create a CNN model for plant disease classification.
    
    Args:
        num_classes: Number of disease classes
        
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
    )
    
    return model

def get_data_generators():
    """ Create data generators for training and validation with data augmentation """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )
    
    # Only rescaling for validation (no augmentation)
    valid_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    print(f"Creating training generator from: {TRAIN_DIR}")
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    print(f"Creating validation generator from: {VALID_DIR}")
    valid_generator = valid_datagen.flow_from_directory(
        VALID_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, valid_generator, train_generator.class_indices

def get_latest_checkpoint(checkpoint_dir):
    """ Return path to latest weight checkpoint and the epoch number completed """
    if not os.path.exists(checkpoint_dir):
        return None, 0
    
    checkpoints = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith("ckpt-") and f.endswith(".weights.h5")
    ]
    if not checkpoints:
        return None, 0
    
    checkpoints.sort()
    latest = checkpoints[-1]
    try:
        epoch_num = int(latest.split("-")[1].split(".")[0])
    except (IndexError, ValueError):
        epoch_num = 0
    return os.path.join(checkpoint_dir, latest), epoch_num

def load_training_history(history_path='training_history.json'):
    """ Load previous training history from file """
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not load training history: {e}")
    return None

def save_training_history(history, history_path='training_history.json'):
    """ Save training history to file """
    try:
        # Convert numpy arrays to lists for JSON serialization
        history_dict = {}
        for key, values in history.history.items():
            history_dict[key] = [float(v) if isinstance(v, (np.floating, np.integer)) else v for v in values]
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not save training history: {e}")

def merge_histories(old_history, new_history):
    """ Merge old and new training histories """
    if old_history is None:
        return new_history.history
    
    merged = {}
    # Get all unique keys from both histories
    all_keys = set(old_history.keys()) | set(new_history.history.keys())
    
    for key in all_keys:
        old_values = old_history.get(key, [])
        new_values = new_history.history.get(key, [])
        merged[key] = old_values + new_values
    
    print(f"Debug: Merged history - old had {len(old_history.get('loss', []))} epochs, new has {len(new_history.history.get('loss', []))} epochs")
    print(f"Debug: Total merged epochs: {len(merged.get('loss', []))}")
    
    return merged

def train_model():
    """ Main training function """
    print("=" * 60)
    print("Plant Disease Detection Model - Training")
    print("=" * 60)
    
    # Check if directories exist
    if not os.path.exists(TRAIN_DIR):
        print(f"Error: Training directory not found: {TRAIN_DIR}")
        return
    
    if not os.path.exists(VALID_DIR):
        print(f"Error: Validation directory not found: {VALID_DIR}")
        return
    
    # Ensure checkpoint directory exists
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # Get data generators
    print("\nLoading data...")
    print(f"Training directory: {TRAIN_DIR}")
    print(f"Validation directory: {VALID_DIR}")
    train_gen, valid_gen, class_indices = get_data_generators()
    
    num_classes = len(class_indices)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Training samples: {train_gen.samples} (from: {TRAIN_DIR})")
    print(f"Validation samples: {valid_gen.samples} (from: {VALID_DIR})")
    
    # Create model
    print("\nCreating CNN model...")
    model = create_model(num_classes)
    model.summary()
    
    # Resume from latest checkpoint if available
    latest_ckpt, initial_epoch = get_latest_checkpoint(CHECKPOINT_DIR)
    old_history = None
    if latest_ckpt:
        model.load_weights(latest_ckpt)
        print(f"Loaded weights from {latest_ckpt}. Resuming at epoch {initial_epoch + 1}.")
        # Load previous training history
        old_history = load_training_history()
        if old_history:
            print(f"Loaded previous training history with {len(old_history.get('loss', []))} epochs.")
    
    # Callbacks
    callbacks = [
        # Save a rolling checkpoint every epoch so training can be resumed
        ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, "ckpt-{epoch:02d}.weights.h5"),
            save_weights_only=True,
            monitor='val_loss',
            save_best_only=False,
            verbose=1
        ),
        # Keep the best full model for deployment
        ModelCheckpoint(
            'plant_disease_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Train the model
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION:")
    print(f"  Training on: {TRAIN_DIR} ({train_gen.samples} samples)")
    print(f"  Validating on: {VALID_DIR} ({valid_gen.samples} samples)")
    print("=" * 60)
    print("\nStarting training...")
    history = model.fit(
        train_gen,  # Training data
        epochs=EPOCHS,
        validation_data=valid_gen,  # Validation data
        callbacks=callbacks,
        verbose=1,
        initial_epoch=initial_epoch
    )
    
    # Merge with previous history if resuming
    if old_history:
        merged_history = merge_histories(old_history, history)
        # Create a simple object to hold merged history
        class HistoryObject:
            def __init__(self, history_dict):
                self.history = history_dict
        full_history = HistoryObject(merged_history)
    else:
        full_history = history
    
    # Save the merged training history
    save_training_history(full_history)
    
    # Save the final model
    model.save('plant_disease_model_final.h5')
    print("\nModel saved as 'plant_disease_model_final.h5'")
    
    # Save class indices for prediction
    with open('class_indices.json', 'w') as f:
        json.dump(class_indices, f, indent=4)
    print("Class indices saved as 'class_indices.json'")
    
    # Plot training history
    plot_training_history(full_history)
    
    # Evaluate the model
    print("\nEvaluating model on validation set...")
    results = model.evaluate(valid_gen, verbose=1)
    print(f"Validation Loss: {results[0]:.4f}")
    print(f"Validation Accuracy: {results[1]:.4f}")
    if len(results) > 2:
        print(f"Top-3 Accuracy: {results[2]:.4f}")
    
    print("\nTraining completed!")

def plot_training_history(history):
    """ Plot training history """
    # Handle both history objects and dictionaries
    if isinstance(history, dict):
        history_dict = history
    elif hasattr(history, 'history'):
        history_dict = history.history
    else:
        print("Warning: No training history available to plot.")
        return
    
    if not history_dict:
        print("Warning: Training history is empty.")
        return
    
    # Debug: Print available keys
    print(f"\nDebug: Available history keys: {list(history_dict.keys())}")
    
    # Check available keys (handle both 'accuracy'/'acc' and 'val_accuracy'/'val_acc')
    acc_key = 'accuracy' if 'accuracy' in history_dict else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history_dict else 'val_acc'
    
    # Check if we have any data
    if acc_key not in history_dict or len(history_dict[acc_key]) == 0:
        print(f"Warning: No accuracy data found in training history. Key '{acc_key}' not found or empty.")
        print(f"Available keys: {list(history_dict.keys())}")
        return
    
    if 'loss' not in history_dict or len(history_dict['loss']) == 0:
        print("Warning: No loss data found in training history.")
        return
    
    # Debug: Print data lengths
    num_epochs = len(history_dict[acc_key])
    print(f"Debug: Plotting {num_epochs} epoch(s) of data")
    print(f"Debug: Accuracy data length: {len(history_dict[acc_key])}")
    print(f"Debug: Loss data length: {len(history_dict['loss'])}")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    epochs = range(1, num_epochs + 1)
    axes[0].plot(epochs, history_dict[acc_key], label='Training Accuracy', marker='o', linewidth=2, markersize=8)
    if val_acc_key in history_dict and len(history_dict[val_acc_key]) > 0:
        axes[0].plot(epochs, history_dict[val_acc_key], label='Validation Accuracy', marker='s', linewidth=2, markersize=8)
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    # Set x-axis to show integer epochs
    if num_epochs == 1:
        axes[0].set_xlim(0.5, 1.5)
        axes[0].set_xticks([1])
    else:
        axes[0].set_xlim(0.5, num_epochs + 0.5)
        axes[0].set_xticks(range(1, num_epochs + 1))
    
    # Plot loss
    axes[1].plot(epochs, history_dict['loss'], label='Training Loss', marker='o', linewidth=2, markersize=8)
    if 'val_loss' in history_dict and len(history_dict['val_loss']) > 0:
        axes[1].plot(epochs, history_dict['val_loss'], label='Validation Loss', marker='s', linewidth=2, markersize=8)
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    # Set x-axis to show integer epochs
    if num_epochs == 1:
        axes[1].set_xlim(0.5, 1.5)
        axes[1].set_xticks([1])
    else:
        axes[1].set_xlim(0.5, num_epochs + 0.5)
        axes[1].set_xticks(range(1, num_epochs + 1))
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("\nTraining history plot saved as 'training_history.png'")
    plt.close()  # Close the figure to free memory

if __name__ == "__main__":
    # Check GPU availability
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
    
    train_model()

