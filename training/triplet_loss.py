# training/triplet_loss.py
import tensorflow as tf

def triplet_loss(margin=0.2):
    """Triplet loss function"""
    def loss(y_true, y_pred):
        batch_size = tf.shape(y_pred)[0] // 3
        
        # Split into anchor, positive, negative
        anchor = y_pred[:batch_size]
        positive = y_pred[batch_size:2*batch_size]
        negative = y_pred[2*batch_size:3*batch_size]
        
        # Calculate distances
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # Compute loss
        basic_loss = tf.maximum(pos_dist - neg_dist + margin, 0.0)
        return tf.reduce_mean(basic_loss)
    
    return loss