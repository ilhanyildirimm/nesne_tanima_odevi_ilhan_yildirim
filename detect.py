"""Görselde nesne tespiti yapan, kutuları çizen ve sonucu kaydeden bölüm."""
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from dataset import (ADIM, GENISLIK, KARE, UST, kaydet, oku, panorama_mi,
                     panoramayi_bol)
from ocr import tabela_oku

RENKLER = {"cop_konteyneri": "lime", "bina": "deepskyblue", "lamba_diregi": "yellow",
           "rogar_kapagi": "violet", "tabela": "orangered"}


def model_yukle(yol="model/best.pt"):
    if not Path(yol).exists():
        raise FileNotFoundError(f"Model dosyası yok: {yol}")
    return YOLO(yol)


def tespit_et(model, img, min_guven=0.25, imgsz=1920):
    panorama = panorama_mi(img)
    kareler = panoramayi_bol(img) if panorama else [img]
    adaylar = []

    for i, kare in enumerate(kareler):
        for kutu in model.predict(kare, conf=min_guven, imgsz=imgsz, verbose=False)[0].boxes:
            x1, y1, x2, y2 = map(int, kutu.xyxy[0].tolist())
            sinif = model.names[int(kutu.cls)]
            x, y, kesik = x1, y1, False
            if panorama:
                kesik = x1 < 5 or x2 > KARE - 5
                if kesik and x2 - x1 < KARE - ADIM:
                    continue
                x, y = (x1 + i * ADIM) % GENISLIK, y1 + UST
            adaylar.append({"sinif": sinif, "guven": round(float(kutu.conf), 3),
                            "x": x, "y": y, "genislik": x2 - x1, "yukseklik": y2 - y1,
                            "metin": "", "kirpik": kare[y1:y2, x1:x2], "kesik": kesik})

    tespitler = binalari_birlestir(tekrarlari_sil(adaylar))
    for t in tespitler:
        kirpik = t.pop("kirpik")
        t.pop("kesik")
        if t["sinif"] == "tabela":
            t["metin"] = tabela_oku(kirpik)
        t["tarih"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return tespitler


def tekrarlari_sil(adaylar, esik=0.5):
    """İki karede birden bulunan nesnelerden güveni yüksek olanı tutar (NMS)."""
    kalan = []
    for sinif in {a["sinif"] for a in adaylar}:
        grup = [a for a in adaylar if a["sinif"] == sinif]
        kutular = [[a["x"], a["y"], a["genislik"], a["yukseklik"]] for a in grup]
        secilen = cv2.dnn.NMSBoxes(kutular, [a["guven"] for a in grup], 0, esik)
        kalan += [grup[i] for i in np.array(secilen).flatten()]
    return kalan


def binalari_birlestir(tespitler):
    sonuc = []
    for a in sorted(tespitler, key=lambda t: -t["guven"]):
        for b in sonuc:
            if a["sinif"] == b["sinif"] == "bina" and (a["kesik"] or b["kesik"]):
                if parcalari_birlestir(a, b):
                    break
        else:
            sonuc.append(a)
    return sonuc


def parcalari_birlestir(a, b):
    if min(a["yukseklik"], b["yukseklik"]) < 0.6 * max(a["yukseklik"], b["yukseklik"]):
        return False
    alt = min(a["y"] + a["yukseklik"], b["y"] + b["yukseklik"])
    for kayma in (0, -GENISLIK, GENISLIK):       # panoramanın iki ucu bitişik
        ax = a["x"] + kayma
        sag = min(ax + a["genislik"], b["x"] + b["genislik"])
        ortak = max(0, sag - max(ax, b["x"])) * max(0, alt - max(a["y"], b["y"]))
        if ortak > 0.5 * min(a["genislik"] * a["yukseklik"], b["genislik"] * b["yukseklik"]):
            sol, ust = min(ax, b["x"]), min(a["y"], b["y"])
            sag = max(ax + a["genislik"], b["x"] + b["genislik"])
            alt = max(a["y"] + a["yukseklik"], b["y"] + b["yukseklik"])
            b.update(x=sol % GENISLIK, y=ust, genislik=sag - sol, yukseklik=alt - ust)
            return True
    return False


def ciz(img, tespitler):
    """Kutu, sınıf, güven ve tabela metnini çizer."""
    resim = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    kalem = ImageDraw.Draw(resim)
    boyut = img.shape[1] // 140 if panorama_mi(img) else max(16, max(img.shape[:2]) // 60)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), boyut)

    for t in tespitler:
        renk = RENKLER.get(t["sinif"], "white")
        yazi = f"{t['sinif']} {t['guven']:.2f} {t['metin']}".strip()
        konumlar = [t["x"]]
        if t["x"] + t["genislik"] > img.shape[1]:  
            konumlar.append(t["x"] - img.shape[1])
        for x in konumlar:
            y = t["y"]
            kalem.rectangle([x, y, x + t["genislik"], y + t["yukseklik"]],
                            outline=renk, width=max(2, boyut // 8))
            sol = max(0, min(x, img.shape[1] - kalem.textlength(yazi, font=font)))
            yer = (sol, max(y - boyut - 6, 0))
            kalem.rectangle(kalem.textbbox(yer, yazi, font=font), fill=renk)
            kalem.text(yer, yazi, fill="black", font=font)
    return cv2.cvtColor(np.array(resim), cv2.COLOR_RGB2BGR)


def isle(model, yol, cikti="output", min_guven=0.25):
    """Tek görseli işler, kutulu görseli ve JSON dosyasını kaydeder."""
    yol, cikti = Path(yol), Path(cikti)
    img = oku(yol)
    tespitler = [{"gorsel": yol.name, **t} for t in tespit_et(model, img, min_guven)]

    cikti.mkdir(parents=True, exist_ok=True)
    resim_yolu = cikti / f"{yol.stem}_sonuc.jpg"
    kaydet(resim_yolu, ciz(img, tespitler))
    (cikti / f"{yol.stem}.json").write_text(
        json.dumps(tespitler, ensure_ascii=False, indent=2), encoding="utf-8")
    return tespitler, str(resim_yolu)
