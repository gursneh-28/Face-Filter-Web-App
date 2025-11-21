import cv2
import numpy as np
from src.registration_system import RegistrationSystem
from src.face_detector import FaceDetector
from src.face_encoder import FaceEncoder
from src.database_manager import DatabaseManager


class FaceRecognitionSystem:
    def __init__(self, threshold=0.5):
        self.face_detector = FaceDetector()
        self.face_encoder = FaceEncoder()
        self.database = DatabaseManager()
        self.threshold = threshold
    
    def run_recognition(self):
        """Main recognition loop"""
        cap = cv2.VideoCapture(0)
        print("Starting face recognition... Press Q to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            display_frame = frame.copy()
            
            for face in faces:
                x, y, w, h = face['box']
                
                try:
                    # Extract and process face
                    face_image = self.face_detector.extract_face(frame, face)
                    embedding = self.face_encoder.get_embedding(face_image)
                    
                    # Find match in database
                    match = self.database.find_match(embedding, self.threshold)
                    
                    if match:
                        status = "ACCESS GRANTED" if match['allowed'] else "ACCESS DENIED"
                        color = (0, 255, 0) if match['allowed'] else (0, 0, 255)
                        name = match['name']
                        print(f"✅ MATCH: {name} (distance: {match['distance']:.3f})")
                    else:
                        status = "UNKNOWN PERSON"
                        color = (0, 165, 255)  # Orange
                        name = "Unknown"
                        # Debug: show why no match
                        min_distance = float('inf')
                        for person_id, person_data in self.database.database.items():
                            distance = np.linalg.norm(embedding - person_data['embedding'])
                            if distance < min_distance:
                                min_distance = distance
                        print(f"❌ NO MATCH (min distance: {min_distance:.3f}, threshold: {self.threshold})")
                    
                    # Draw results
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(display_frame, name, (x, y-50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(display_frame, status, (x, y-20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                except Exception as e:
                    print(f"Recognition error: {e}")
                    # Draw error box
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                    cv2.putText(display_frame, "Error", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Face Recognition System - Press Q to quit', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    print("=" * 50)
    print("    Face Recognition & Access Control System")
    print("=" * 50)
    
    system = FaceRecognitionSystem(threshold=0.5)  # Use 0.5 threshold
    registration = RegistrationSystem()
    
    while True:
        print("\nMain Menu:")
        print("1. Register New Person")
        print("2. Start Face Recognition") 
        print("3. Exit")
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == '1':
            name = input("Enter person's name: ").strip()
            if name:
                registration.register_person(name)
            else:
                print("Invalid name!")
        
        elif choice == '2':
            system.run_recognition()
        
        elif choice == '3':
            print("Thank you for using the system!")
            break
        
        else:
            print("Invalid choice!")

if __name__ == "__main__":
    main()