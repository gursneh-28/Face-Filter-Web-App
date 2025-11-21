# src/face_detector.py
import cv2
import numpy as np
from mtcnn import MTCNN

class FaceDetector:
    def __init__(self):
        self.detector = MTCNN()
    
    def detect_faces(self, image):
        """Detect faces in image using MTCNN"""
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = self.detector.detect_faces(rgb_image)
        return results
    
    def extract_face(self, image, face_result, target_size=(160, 160)):
        """Extract and preprocess face from detection result"""
        x, y, width, height = face_result['box']
        
        # Ensure coordinates are within image boundaries and valid
        x, y = max(0, x), max(0, y)
        width = min(width, image.shape[1] - x)
        height = min(height, image.shape[0] - y)
        
        # Check if face region is valid (not empty)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid face dimensions: {width}x{height}")
        
        # Extract face region
        face = image[y:y+height, x:x+width]
        
        # Check if face region is not empty
        if face.size == 0:
            raise ValueError("Extracted face region is empty")
        
        # Resize to target size
        face_resized = cv2.resize(face, target_size)
        
        # Convert to RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        return face_rgb