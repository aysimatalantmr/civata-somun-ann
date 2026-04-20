import gradio as gr
import numpy as np
from keras.models import load_model
from PIL import Image

# Eğittiğimiz modeli yüklüyoruz
model = load_model('../models/bolt_nut_model.keras')

def predict_bolt_or_nut(img):
    # Ön işleme
    img = Image.fromarray(img.astype('uint8')).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img).reshape((1, 784)).astype('float32') / 255
    
    # Tahmin
    prediction = model.predict(img_array)
    classes = ['Cıvata (Bolt)', 'Somun (Nut)']
    return {classes[i]: float(prediction[0][i]) for i in range(2)}

interface = gr.Interface(
    fn=predict_bolt_or_nut, 
    inputs="image", 
    outputs=gr.Label(num_top_classes=2),
    title="Cıvata vs Somun Sınıflandırıcı"
)

if __name__ == "__main__":
    interface.launch()