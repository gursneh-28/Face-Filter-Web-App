import json
import numpy as np
import os
from datetime import datetime

class DatabaseManager:
    def __init__(self, db_path='database/face_database.json'):
        self.db_path = db_path
        os.makedirs('database', exist_ok=True)
        self.database = self.load_database()
    
    def load_database(self):
        """Load database from JSON file"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            
            # Convert embeddings back to numpy arrays
            for person_id, person_data in data.items():
                person_data['embedding'] = np.array(person_data['embedding'])
            
            return data
        return {}
    
    def save_database(self):
        """Save database to JSON file"""
        # Convert numpy arrays to lists for JSON
        save_data = {}
        for person_id, person_data in self.database.items():
            save_data[person_id] = {
                'name': person_data['name'],
                'embedding': person_data['embedding'].tolist(),
                'allowed': person_data['allowed'],
                'registered_date': person_data.get('registered_date', datetime.now().isoformat())
            }
        
        with open(self.db_path, 'w') as f:
            json.dump(save_data, f, indent=2)
    
    def add_person(self, name, embedding, allowed=True):
        """Add a new person to database"""
        person_id = f"person_{len(self.database) + 1:03d}"
        
        self.database[person_id] = {
            'name': name,
            'embedding': embedding,
            'allowed': allowed,
            'registered_date': datetime.now().isoformat()
        }
        
        self.save_database()
        return person_id
    
    def find_match(self, query_embedding, threshold=0.6):
        """Find closest match in database"""
        min_distance = float('inf')
        best_match = None
        
        for person_id, person_data in self.database.items():
            distance = np.linalg.norm(query_embedding - person_data['embedding'])
            
            if distance < min_distance and distance < threshold:
                min_distance = distance
                best_match = {
                    'person_id': person_id,
                    'name': person_data['name'],
                    'allowed': person_data['allowed'],
                    'distance': distance
                }
        
        return best_match