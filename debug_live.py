# debug_live.py - Updated version
import sys
sys.path.append('src')

from src.face_detector import FaceDetector
from src.face_encoder import FaceEncoder
from src.database_manager import DatabaseManager
import cv2
import numpy as np

def debug_live_recognition():
    print("🔍 Debugging Live Recognition")
    print("=" * 40)
    
    detector = FaceDetector()
    encoder = FaceEncoder()
    db = DatabaseManager()
    
    # Show registered people
    print("📋 Registered People:")
    for person_id, person_data in db.database.items():
        print(f"  {person_id}: {person_data['name']}")
    
    cap = cv2.VideoCapture(0)
    print("\n🎥 Starting live debug... Press Q to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        faces = detector.detect_faces(frame)
        display_frame = frame.copy()
        
        for i, face in enumerate(faces):
            x, y, w, h = face['box']
            
            try:
                # Extract face
                face_img = detector.extract_face(frame, face)
                
                # Get embedding
                embedding = encoder.get_embedding(face_img)
                
                # Find match and calculate ALL distances
                min_distance = float('inf')
                best_match = None
                all_distances = []
                
                for person_id, person_data in db.database.items():
                    distance = np.linalg.norm(embedding - person_data['embedding'])
                    all_distances.append((person_data['name'], distance))
                    
                    if distance < min_distance:
                        min_distance = distance
                        best_match = person_data['name']
                
                # Show ALL distances
                status = f"Min: {min_distance:.3f}"
                if min_distance < 0.5:
                    status = f"MATCH: {best_match} ({min_distance:.3f})"
                    color = (0, 255, 0)
                else:
                    status = f"NO MATCH ({min_distance:.3f})"
                    color = (0, 0, 255)
                
                print(f"Face {i}: {status}")
                for name, dist in all_distances:
                    print(f"  - {name}: {dist:.3f}")
                
                # Draw
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(display_frame, status, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
            except Exception as e:
                print(f"Face {i}: Error - {e}")
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                cv2.putText(display_frame, f"Error", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        cv2.imshow('Debug - Press Q to quit', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    debug_live_recognition()