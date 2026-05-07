# Hocaya Açıklama

Bu proje, deepfake tespitinde CNN modelinin nasıl çalıştığını göstermek için hazırlanmış çalıştırılabilir bir prototiptir.

Gerçek FaceForensics++ veri seti çok büyük olduğu ve eğitim için yüksek donanım istediği için bu demo sentetik veri kullanır. Sentetik veride Real ve Fake sınıfları vardır. Fake sınıfına blok bozulmaları, çizgi artifactleri ve doku tutarsızlıkları eklenmiştir.

## Derin Öğrenme Nerede Kullanılıyor?

- Conv2D katmanları görüntüden otomatik özellik çıkarır.
- ReLU aktivasyonu modelin doğrusal olmayan ilişkileri öğrenmesini sağlar.
- MaxPooling önemli özellikleri koruyarak boyutu küçültür.
- Dense katmanı sınıflandırma yapar.
- BCEWithLogitsLoss hata değerini ölçer.
- Adam optimizer ağırlıkları günceller.

## Değerlendirme

Model şu metriklerle değerlendirilir:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Accuracy tek başına yeterli değildir. Deepfake tespitinde özellikle False Negative hatası tehlikelidir; çünkü fake içerik gerçek gibi kabul edilebilir.
