import os
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
from PIL import Image

# Configuration
IMG_SIZE = 224
MODEL_PATH = 'plant_disease_model_final.h5'
CLASS_INDICES_PATH = 'class_indices.json'

def load_model_and_classes():
    """ Load the trained model and class indices """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Please train the model first.")
    
    if not os.path.exists(CLASS_INDICES_PATH):
        raise FileNotFoundError(f"Class indices file not found: {CLASS_INDICES_PATH}. Please train the model first.")
    
    # Load model
    print(f"Loading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    
    # Load class indices
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    
    # Create reverse mapping (index to class name)
    reverse_class_indices = {v: k for k, v in class_indices.items()}
    
    return model, class_indices, reverse_class_indices

def preprocess_image(img_path):
    """ Preprocess an image for prediction """
    # Load and resize image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    
    # Convert to array
    img_array = image.img_to_array(img)
    
    # Expand dimensions to match model input shape (batch dimension)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Normalize pixel values
    img_array = img_array / 255.0
    
    return img_array, img

def predict_disease(model, reverse_class_indices, img_path, top_k=3):
    """ Predict plant disease from an image """
    # Preprocess image
    img_array, original_img = preprocess_image(img_path)
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    
    # Get top k predictions
    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        class_name = reverse_class_indices[idx]
        confidence = predictions[0][idx] * 100
        results.append((class_name, confidence))
    
    return results, original_img

def format_class_name(class_name):
    """ Format class name for better readability """
    if '___' in class_name:
        plant, disease = class_name.split('___')
        return f"{plant.replace('_', ' ').title()} - {disease.replace('_', ' ').title()}"
    return class_name.replace('_', ' ').title()

def predict_single_image(img_path, model=None, reverse_class_indices=None):
    """ Predict disease for a single image and display results """
    # Load model if not provided
    if model is None or reverse_class_indices is None:
        model, _, reverse_class_indices = load_model_and_classes()
    
    # Make prediction
    predictions, original_img = predict_disease(model, reverse_class_indices, img_path)
    
    # Display results
    print("\n" + "=" * 60)
    print(f"Image: {os.path.basename(img_path)}")
    print("=" * 60)
    print("\nTop Predictions:")
    print("-" * 60)
    
    for i, (class_name, confidence) in enumerate(predictions, 1):
        formatted_name = format_class_name(class_name)
        print(f"{i}. {formatted_name}: {confidence:.2f}%")
    
    # Visualize
    plt.figure(figsize=(10, 5))
    
    # Show image
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.axis('off')
    plt.title('Input Image')
    
    # Show predictions
    plt.subplot(1, 2, 2)
    classes = [format_class_name(p[0]) for p in predictions]
    confidences = [p[1] for p in predictions]
    colors = plt.cm.RdYlGn([c/100 for c in confidences])
    
    plt.barh(range(len(classes)), confidences, color=colors)
    plt.yticks(range(len(classes)), classes)
    plt.xlabel('Confidence (%)')
    plt.title('Predictions')
    plt.xlim(0, 100)
    
    # Add confidence values on bars
    for i, conf in enumerate(confidences):
        plt.text(conf + 1, i, f'{conf:.2f}%', va='center')
    
    plt.tight_layout()
    
    # Save plot
    output_name = f"prediction_{os.path.basename(img_path)}.png"
    plt.savefig(output_name, dpi=150, bbox_inches='tight')
    print(f"\nPrediction visualization saved as '{output_name}'")
    
    plt.show()
    
    return predictions

def predict_batch(test_dir):
    """ Predict diseases for all images in a test directory """
    # Load model once
    model, _, reverse_class_indices = load_model_and_classes()
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = []
    
    for file in os.listdir(test_dir):
        if any(file.endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(test_dir, file))
    
    if not image_files:
        print(f"No image files found in {test_dir}")
        return
    
    print(f"\nFound {len(image_files)} images in test directory")
    print("=" * 60)
    
    # Predict for each image
    for img_path in image_files:
        try:
            predictions, _ = predict_disease(model, reverse_class_indices, img_path, top_k=1)
            top_prediction = format_class_name(predictions[0][0])
            confidence = predictions[0][1]
            print(f"{os.path.basename(img_path):40s} -> {top_prediction:50s} ({confidence:.2f}%)")
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict.py <image_path>           # Predict single image")
        print("  python predict.py --batch <test_dir>     # Predict all images in directory")
        print("\nExample:")
        print("  python predict.py plant dataset/test/test/TomatoHealthy1.JPG")
        print("  python predict.py --batch plant dataset/test/test")
    else:
        if sys.argv[1] == '--batch':
            if len(sys.argv) < 3:
                print("Error: Please provide test directory path")
            else:
                predict_batch(sys.argv[2])
        else:
            img_path = sys.argv[1]
            if not os.path.exists(img_path):
                print(f"Error: Image file not found: {img_path}")
            else:
                predict_single_image(img_path)

