import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image
import numpy as np
import cv2

class CustomDataset(Dataset):
    def __init__(self, df, transform=None, label_mapping=[]):
         

        df = df.copy()
        df['label'] = df['class'].map(label_mapping)

        self.df = df
        self.transform = transform

        # Balanceamento por classe
        class_counts = self.df['label'].value_counts().sort_index()
        weights = 1.0 / class_counts
        weights = weights / weights.sum()
        
        sample_weights = self.df['label'].map(weights).values
        self.sample_weights = sample_weights.astype(np.float32)

        self.sampler = WeightedRandomSampler(self.sample_weights, len(self.df), replacement=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.iloc[idx]['path']
        label = self.df.iloc[idx]['label']
       
        image = Image.open(path).convert('RGB')
       
        if image.size[0] < 224 or image.size[1] < 224:
            raise ValueError(f"Image size is too small: {image.size}")

        # Converte para NumPy array se for usar Albumentations
        image = np.array(image)

        if self.transform:
            augmented = self.transform(image=image)
            
            image = augmented['image']
            image=image.float() / 255.0
            

        return image, label 