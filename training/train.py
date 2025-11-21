# training/train.py
import tensorflow as tf
from data_loader import TripletDataLoader
from model import build_face_encoder
from triplet_loss import triplet_loss

def main():
    print("🚀 Starting Face Encoder Training")
    print("=" * 50)
    
    # Configuration
    DATASET_PATH = "lfw-deepfunneled"
    BATCH_SIZE = 32
    EPOCHS = 50
    MODEL_SAVE_PATH = "../models/face_encoder.h5"
    
    # Create data loader
    data_loader = TripletDataLoader(DATASET_PATH, BATCH_SIZE)
    
    # Build model
    model = build_face_encoder()
    model.summary()
    
    # Create triplet model
    anchor_input = tf.keras.Input(shape=(160, 160, 3), name='anchor')
    positive_input = tf.keras.Input(shape=(160, 160, 3), name='positive')
    negative_input = tf.keras.Input(shape=(160, 160, 3), name='negative')
    
    # Shared encoder
    anchor_embedding = model(anchor_input)
    positive_embedding = model(positive_input)
    negative_embedding = model(negative_input)
    
    # Concatenate for triplet loss
    merged_output = tf.keras.layers.Concatenate(axis=0)([
        anchor_embedding, positive_embedding, negative_embedding
    ])
    
    triplet_model = tf.keras.Model(
        inputs=[anchor_input, positive_input, negative_input],
        outputs=merged_output
    )
    
    # Compile
    triplet_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss=triplet_loss(margin=0.2)
    )
    
    print("✅ Starting training...")
    
    # Training loop
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        
        total_loss = 0
        for batch in range(100):  # 100 batches per epoch
            batch_data = data_loader.get_triplet_batch()
            loss = triplet_model.train_on_batch(batch_data, tf.zeros(BATCH_SIZE))
            total_loss += loss
            
            if batch % 20 == 0:
                print(f"  Batch {batch}, Loss: {loss:.4f}")
        
        avg_loss = total_loss / 100
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.save(f"../models/face_encoder_epoch_{epoch+1}.h5")
            print(f"💾 Checkpoint saved: epoch_{epoch+1}")
    
    # Save final model
    model.save(MODEL_SAVE_PATH)
    print(f"✅ Training completed! Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()