# Scenario 7: Image Augmentation Pipeline
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers

def create_augmentation_pipeline():
    """
    Create image augmentation pipeline with rotations, flips, and zoom.
    
    Returns:
        ImageDataGenerator with specified augmentations
    """
    datagen = ImageDataGenerator(
        rotation_range=20,          # Random rotations ±20 degrees
        horizontal_flip=True,       # Random horizontal flips
        zoom_range=0.2,            # Random zoom 0.8x to 1.2x
        rescale=1./255,            # Normalize pixel values
        fill_mode='nearest'        # Fill strategy for transformations
    )
    return datagen

# Alternative using tf.keras.layers (more modern approach)
def create_augmentation_layer():
    """
    Create augmentation layer using tf.keras.layers for use in model.
    
    Returns:
        Sequential model with augmentation layers
    """
    augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.056),  # 20 degrees in radians (20 * pi/180)
        layers.RandomFlip("horizontal"),
        layers.RandomZoom(0.2),
    ])
    return augmentation

# Example usage
augmentation_gen = create_augmentation_pipeline()
augmentation_layer = create_augmentation_layer()
