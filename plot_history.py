import json
import matplotlib.pyplot as plt
import os

def plot_from_json(json_path='training_history.json'):
    """Plot training history from JSON file."""
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found!")
        return
    
    with open(json_path, 'r') as f:
        history_dict = json.load(f)
    
    print(f"Loaded history with {len(history_dict.get('loss', []))} epoch(s)")
    print(f"Available keys: {list(history_dict.keys())}")
    
    # Check for data
    acc_key = 'accuracy' if 'accuracy' in history_dict else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history_dict else 'val_acc'
    
    if acc_key not in history_dict or len(history_dict[acc_key]) == 0:
        print(f"Error: No accuracy data found!")
        return
    
    num_epochs = len(history_dict[acc_key])
    epochs = range(1, num_epochs + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    axes[0].plot(epochs, history_dict[acc_key], label='Training Accuracy', marker='o', linewidth=2, markersize=8)
    if val_acc_key in history_dict and len(history_dict[val_acc_key]) > 0:
        axes[0].plot(epochs, history_dict[val_acc_key], label='Validation Accuracy', marker='s', linewidth=2, markersize=8)
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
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
    if num_epochs == 1:
        axes[1].set_xlim(0.5, 1.5)
        axes[1].set_xticks([1])
    else:
        axes[1].set_xlim(0.5, num_epochs + 0.5)
        axes[1].set_xticks(range(1, num_epochs + 1))
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved as 'training_history.png'")
    plt.show()

if __name__ == "__main__":
    plot_from_json()

