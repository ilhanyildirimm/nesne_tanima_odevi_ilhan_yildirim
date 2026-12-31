import shutil
from pathlib import Path

import cv2
import numpy as np

SINIFLAR = ["cop_konteyneri", "bina", "lamba_diregi", "rogar_kapagi", "tabela"]
UZANTILAR = {".jpg", ".jpeg", ".png"}

GENISLIK, YUKSEKLIK = 7680, 3840   # panorama boyutu
UST, ALT = 560, 2800               # gökyüzü ve araç tavanı dışında kalan bant
KARE, ADIM = 2240, 1536            # kare boyutu ve kareler arası mesafe

EGITIM_BOYUTU = 1920

# Komşu panoramalar aynı sokağı gösterdiği için iki bölge bütün olarak ayrıldı
DOGRULAMA = ["01144", "01145", "01146", "01158", "04156",
             "04157", "04168", "04169", "04180", "04181"]


def oku(yol):
    yol = Path(yol)
    if yol.suffix.lower() not in UZANTILAR:
        raise ValueError(f"Desteklenmeyen format: {yol.name}")
    veri = np.fromfile(yol, dtype=np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    if img is None:
        raise ValueError(f"Bozuk görsel: {yol.name}")
    return img


def kaydet(yol, img):
    cv2.imencode(".jpg", img)[1].tofile(yol)


def panorama_mi(img):
    return img.shape[:2] == (YUKSEKLIK, GENISLIK)


def panoramayi_bol(img):
    """Panoramadan 5 kare üretir. Son kare sağ kenardan sola sarar."""
    bant = img[UST:ALT]
    bant = np.hstack([bant, bant[:, :KARE - ADIM]])
    return [bant[:, i * ADIM:i * ADIM + KARE] for i in range(5)]


def klasoru_bol(girdi, cikti):
    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    sayi = 0
    for yol in sorted(Path(girdi).iterdir()):
        try:
            img = oku(yol)
        except (ValueError, OSError) as hata:
            print("Atlandı:", hata)
            continue
        kareler = panoramayi_bol(img) if panorama_mi(img) else [img]
        for i, kare in enumerate(kareler):
            kaydet(cikti / f"{yol.stem}_{i}.jpg", kare)
            sayi += 1
    print(f"{sayi} kare kaydedildi: {cikti}")


def veri_hazirla(kareler, etiketler, cikti="veri"):
    cikti = Path(cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    for tur in ("images", "labels"):
        for bolum in ("train", "val"):
            (cikti / tur / bolum).mkdir(parents=True)

    sayac = {"train": 0, "val": 0}
    etiketsiz = 0
    for resim in sorted(Path(kareler).glob("*.jpg")):
        etiket = Path(etiketler) / f"{resim.stem}.txt"
        if not etiket.exists():
            etiketsiz += 1
            continue
        # pano_00664_2 -> 00664
        dogrulama = any(resim.stem.startswith(f"pano_{no}_") for no in DOGRULAMA)
        bolum = "val" if dogrulama else "train"
        img = oku(resim)
        oran = min(1, EGITIM_BOYUTU / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=oran, fy=oran, interpolation=cv2.INTER_AREA)
        kaydet(cikti / "images" / bolum / resim.name, img)
        shutil.copy(etiket, cikti / "labels" / bolum)
        sayac[bolum] += 1

    satirlar = ["train: images/train", "val: images/val", "names:"]
    satirlar += [f"  {i}: {ad}" for i, ad in enumerate(SINIFLAR)]
    (cikti / "data.yaml").write_text("\n".join(satirlar), encoding="utf-8")
    shutil.make_archive(str(cikti), "zip", ".", cikti)  # Colab'a yüklenecek dosya
    print(f"Eğitim: {sayac['train']}, doğrulama: {sayac['val']}, "
          f"etiketi olmadığı için atlanan: {etiketsiz}")
