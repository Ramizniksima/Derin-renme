# Deepfake Detection CNN Prototype

Bu proje Derin Öğrenme dersi için hazırlanmış çalıştırılabilir bir prototiptir.

## Amaç
Deepfake tespitinde CNN modelinin görsel artifact ve doku bozulmalarını nasıl öğrendiğini göstermek.

## Not
Gerçek FaceForensics++ veri seti çok büyük olduğu için bu demo sentetik Real/Fake veri üretir. Ama model gerçekten eğitilir, learning curve, confusion matrix ve metrikler üretilir.

## Kurulum
```bash
pip install -r requirements.txt
```

## Çalıştırma
```bash
python main.py
```

## Çıktılar
`outputs/` klasöründe:
- learning_curve.png
- confusion_matrix.png
- sample_predictions.png
- metrics.json
- trained_model.pth
