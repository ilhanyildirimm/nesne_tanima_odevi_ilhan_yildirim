"""Önceden eğitilmiş YOLO modelini kendi sınıflarımızla eğitir."""
import shutil
from pathlib import Path

from ultralytics import YOLO

# Parlaklık, kaydırma ve yatay çevirme YOLO'da varsayılan olarak açık.
# Buradakiler modelin fotoğrafları ezberlemesini zorlaştırır.
AYARLAR = {
    "degrees": 5,            # hafif döndür
    "scale": 0.7,            # nesneleri daha çok büyütüp küçült
    "mixup": 0.15,           # bazen iki fotoğrafı üst üste bindir
    "weight_decay": 0.001,   # tek tek örneklere aşırı uymayı cezalandır
    "cos_lr": True,          # öğrenme hızını yumuşak azalt
    "close_mosaic": 20,      # son 20 turda mozaiği kapat
}


def egit(model_adi="yolo11n.pt", data="veri/data.yaml", epochs=100, imgsz=1920, batch=4):
    if not Path(data).exists():
        raise FileNotFoundError(f"{data} yok. Önce 'hazirla' komutunu çalıştır.")

    model = YOLO(model_adi)
    model.train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, **AYARLAR)

    Path("model").mkdir(exist_ok=True)
    shutil.copy(model.trainer.best, "model/best.pt")

    sonuc = YOLO("model/best.pt").val(data=data, imgsz=imgsz, batch=batch).box
    print(f"Precision: {sonuc.mp:.3f}")
    print(f"Recall:    {sonuc.mr:.3f}")
    print(f"mAP50:     {sonuc.map50:.3f}")
    print(f"mAP50-95:  {sonuc.map:.3f}")
