import os
import numpy as np
from PIL import Image

def preprocess_images(folder_path, img_size=(28, 28)):
    data = []
    if not os.path.exists("C:\\Users\\Aysima\\Desktop\\lab_data"):
        return np.array([])
        
    for file in os.listdir(folder_path):
        if file.endswith(('.jpg', '.png', '.jpeg')):
            try:
                img = Image.open(os.path.join(folder_path, file)).convert('L')
                img = img.resize(img_size)
                data.append(np.array(img))
            except Exception as e:
                print(f"Hata: {file} yüklenemedi. {e}")
    return np.array(data)