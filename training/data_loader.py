# training/data_loader.py
import os
import random
import numpy as np
import cv2

class TripletDataLoader:
    def __init__(self, dataset_path, batch_size=32, image_size=(160, 160)):
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.image_size = image_size
        
        # Load dataset structure
        self.people = self._load_people()
        self.people_names = list(self.people.keys())
        
        print(f"📊 Dataset loaded: {len(self.people)} people")
        
    def _load_people(self):
        """Load all people with their image paths"""
        people = {}
        for person_name in os.listdir(self.dataset_path):
            person_path = os.path.join(self.dataset_path, person_name)
            if os.path.isdir(person_path):
                images = [os.path.join(person_path, f) for f in os.listdir(person_path) 
                         if f.lower().endswith('.jpg')]
                if len(images) >= 2:  # Only use people with 2+ images
                    people[person_name] = images
        return people
    
    def _preprocess_image(self, image_path):
        """Load and preprocess image"""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.image_size)
        image = image.astype('float32') / 255.0  # Normalize to [0,1]
        return image
    
    def get_triplet_batch(self):
        """Generate one batch of triplets"""
        anchors, positives, negatives = [], [], []
        
        for _ in range(self.batch_size):
            # Pick anchor person
            anchor_person = random.choice(self.people_names)
            anchor_images = self.people[anchor_person]
            
            # Pick two different images from same person
            anchor_img, positive_img = random.sample(anchor_images, 2)
            
            # Pick different person for negative
            negative_person = random.choice([p for p in self.people_names if p != anchor_person])
            negative_img = random.choice(self.people[negative_person])
            
            # Preprocess images
            anchors.append(self._preprocess_image(anchor_img))
            positives.append(self._preprocess_image(positive_img))
            negatives.append(self._preprocess_image(negative_img))
        
        return [np.array(anchors), np.array(positives), np.array(negatives)]