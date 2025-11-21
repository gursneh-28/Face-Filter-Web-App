# training/model.py
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_face_encoder(input_shape=(160, 160, 3)):
    """Build Inception-ResNet-v1 inspired face encoder"""
    
    inputs = tf.keras.Input(shape=input_shape)
    
    # Stem
    x = layers.Conv2D(32, 3, strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)  # 80x80
    
    # Conv blocks
    x = layers.Conv2D(64, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)  # 40x40
    
    x = layers.Conv2D(128, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)  # 20x20
    
    x = layers.Conv2D(256, 3, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)  # 256
    
    # Embedding layers
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128)(x)  # 128D embedding
    
    # L2 normalization
    outputs = layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1))(x)
    
    model = Model(inputs, outputs)
    return model