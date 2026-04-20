# Cıvata ve Somun Sınıflandırıcı (ANN)

Bu proje, derin öğrenme (ANN) kullanarak cıvata ve somun resimlerini birbirinden ayırt eden bir model içerir.

## Özellikler
- **Veri Toplama:** `bing-image-downloader` ile otomatik görüntü toplama.
- **Model:** 512 nöronlu gizli katmana sahip Keras tabanlı Yapay Sinir Ağı.
- **Arayüz:** Gradio kullanılarak oluşturulmuş kullanıcı arayüzü.

## Kurulum
1. Gerekli kütüphaneleri yükleyin: `pip install -r requirements.txt`
2. Modeli eğitmek için: `python train.py`
3. Arayüzü başlatmak için: `python app.py`
