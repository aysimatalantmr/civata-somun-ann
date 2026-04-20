import os
import numpy as np
from keras import models, layers
from keras.utils import to_categorical
from data_loader import preprocess_images

# Mevcut dosyanın konumuna göre ana dizini bul
base_dir = os.path.dirname(os.path.abspath(__file__))
# Bir üst klasöre çık ve lab_data'ya git
bolt_path = os.path.join(base_dir, '..', 'lab_data', 'hex bolt isolated')
nut_path = os.path.join(base_dir, '..', 'lab_data', 'metal nut isolated')

# Verileri yükle
bolt_data = preprocess_images(bolt_path)
nut_data = preprocess_images(nut_path)

X = np.concatenate((bolt_data, nut_data), axis=0)
y = np.array([0]*len(bolt_data) + [1]*len(nut_data))

# Normalizasyon
X_flat = X.reshape((len(X), 28 * 28)).astype('float32') / 255
y_categorical = to_categorical(y)

# Model mimarisi
model = models.Sequential([
    layers.Dense(512, activation='relu', input_shape=(784,)),
    layers.Dense(2, activation='softmax')
])

model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])

# Eğitim
print("Model eğitiliyor...")
model.fit(X_flat, y_categorical, epochs=20, batch_size=4)

# Kaydetme
if not os.path.exists('../models'):
    os.makedirs('../models')
model.save('../models/bolt_nut_model.keras')
print("Model 'models/bolt_nut_model.keras' olarak kaydedildi.")
