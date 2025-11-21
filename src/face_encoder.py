# src/face_encoder.py
import tensorflow as tf
import numpy as np
import os

class FaceEncoder:
    def __init__(self, model_path='models/face_encoder.h5'):
        print("🚀 Loading Trained Face Encoder...")
        
        # Build the fixed model architecture
        self.model = self._build_fixed_model()
        
        # Load trained weights
        if os.path.exists(model_path):
            try:
                self.model.load_weights(model_path)
                print("✅ Trained weights loaded successfully!")
            except Exception as e:
                print(f"❌ Error loading weights: {e}")
                print("⚠️ Using untrained model")
        else:
            print(f"❌ Model file not found: {model_path}")
            print("⚠️ Using untrained model")
    
    def _build_fixed_model(self):
        """Build the same model architecture used in training"""
        inputs = tf.keras.Input(shape=(160, 160, 3))
        
        # Stem
        x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same')(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        
        # Conv blocks
        x = tf.keras.layers.Conv2D(64, 3, padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        
        x = tf.keras.layers.Conv2D(128, 3, padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        
        x = tf.keras.layers.Conv2D(256, 3, padding='same')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        
        # Embedding layers
        x = tf.keras.layers.Dense(512, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128)(x)
        
        # Fixed Lambda layer
        outputs = tf.keras.layers.Lambda(
            lambda x: tf.math.l2_normalize(x, axis=1),
            output_shape=(128,)
        )(x)
        
        model = tf.keras.Model(inputs, outputs)
        return model
    
    def get_embedding(self, face_image):
        """Generate embedding using our trained model"""
        # Preprocess (normalize to [0,1] like in training)
        face_normalized = face_image.astype('float32') / 255.0
        face_batch = np.expand_dims(face_normalized, axis=0)
        
        # Generate embedding
        embedding = self.model.predict(face_batch, verbose=0)
        return embedding[0]