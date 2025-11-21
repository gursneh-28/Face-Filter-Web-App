import cv2
import numpy as np
from .face_detector import FaceDetector
from .face_encoder import FaceEncoder
from .database_manager import DatabaseManager

class RegistrationSystem:
    def __init__(self):
        self.face_detector = FaceDetector()
        self.face_encoder = FaceEncoder()
        self.database = DatabaseManager()
    
    def register_person(self, name, num_samples=3):
        """Register a new person by capturing multiple face samples"""
        print(f"Starting registration for: {name}")
        print("Please look at the camera. Press SPACE to capture, Q to quit")
        
        cap = cv2.VideoCapture(0)
        embeddings = []
        sample_count = 0
        
        while sample_count < num_samples:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            display_frame = frame.copy()
            
            if len(faces) == 1:
                # Draw bounding box
                x, y, w, h = faces[0]['box']
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(display_frame, f'Sample {sample_count+1}/{num_samples}', 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Registration - SPACE to capture, Q to quit', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # SPACE to capture
                if len(faces) == 1:
                    try:
                        face_image = self.face_detector.extract_face(frame, faces[0])
                        embedding = self.face_encoder.get_embedding(face_image)
                        embeddings.append(embedding)
                        sample_count += 1
                        print(f"✓ Captured sample {sample_count}/{num_samples}")
                    except Exception as e:
                        print(f"Error processing face: {e}")
            
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        if embeddings:
            # Calculate mean embedding
            mean_embedding = np.mean(embeddings, axis=0)
            
            # Add to database
            person_id = self.database.add_person(name, mean_embedding, allowed=True)
            print(f"✓ Successfully registered {name} (ID: {person_id})")
            return True
        
        print("✗ Registration failed - no valid samples")
        return False