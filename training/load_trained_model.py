# training/load_trained_model.py
import tensorflow as tf
import numpy as np

def build_face_encoder_with_fixed_lambda(input_shape=(160, 160, 3)):
    """Build the same model but with fixed Lambda layer"""
    
    inputs = tf.keras.Input(shape=input_shape)
    
    # Stem
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)  # 80x80
    
    # Conv blocks
    x = tf.keras.layers.Conv2D(64, 3, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)  # 40x40
    
    x = tf.keras.layers.Conv2D(128, 3, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)  # 20x20
    
    x = tf.keras.layers.Conv2D(256, 3, padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)  # 256
    
    # Embedding layers
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128)(x)  # 128D embedding
    
    # FIXED Lambda layer with output_shape
    outputs = tf.keras.layers.Lambda(
        lambda x: tf.math.l2_normalize(x, axis=1),
        output_shape=(128,)  # This fixes the loading issue
    )(x)
    
    model = tf.keras.Model(inputs, outputs)
    return model

def load_trained_weights(model, weights_path):
    """Load trained weights into the fixed model"""
    try:
        model.load_weights(weights_path)
        print("✅ Weights loaded successfully!")
        return model
    except Exception as e:
        print(f"❌ Error loading weights: {e}")
        return None

def test_fixed_model():
    """Test the fixed model with trained weights"""
    print("🧪 Testing Fixed Model")
    print("=" * 40)
    
    # Build fixed model
    model = build_face_encoder_with_fixed_lambda()
    print("✅ Fixed model built")
    
    # Load trained weights
    weights_path = "../models/face_encoder.h5"
    model = load_trained_weights(model, weights_path)
    
    if model is None:
        print("❌ Failed to load weights")
        return
    
    # Test the model
    print("\n📊 Testing model inference...")
    
    # Create dummy input
    dummy_input = np.random.randn(1, 160, 160, 3).astype('float32')
    embedding = model.predict(dummy_input, verbose=0)
    
    print(f"✅ Model works! Output shape: {embedding.shape}")
    print(f"✅ Embedding norm: {np.linalg.norm(embedding):.4f}")
    
    return model

if __name__ == "__main__":
    test_fixed_model()