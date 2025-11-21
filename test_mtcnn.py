# test_mtcnn.py
from src.face_detector import FaceDetector
import cv2

def test_face_detection():
    print("Testing MTCNN Face Detection...")
    detector = FaceDetector()
    
    cap = cv2.VideoCapture(0)
    print("Webcam opened. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Detect faces
        faces = detector.detect_faces(frame)
        
        # Draw bounding boxes
        for face in faces:
            x, y, w, h = face['box']
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('MTCNN Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("MTCNN test completed!")

if __name__ == "__main__":
    test_face_detection()