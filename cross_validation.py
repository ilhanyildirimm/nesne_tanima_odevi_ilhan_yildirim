from pathlib import Path

from ultralytics import YOLO

from dataset import SINIFLAR
from train import AYARLAR

# Aynı bölgenin panoramaları hep aynı katta, model sınavda tanıdık sokak görmesin
KATLAR = [
    "01144 01145 01146 01158 04156 04157 04168 04169 04180 04181",
    "00003 00057 00063 02608 02609 02610 02620 02621 02622",
    "00027 00031 00401 00687 03112 03113 03114 03124 03125 03126",
    "00098 01648 01649 01650 01660 03988 03989 04000 04001",
    "00652 00653 00654 00655 00656 00664 00665 00666 00667 00668",
]


def main(epochs=100, imgsz=1920, batch=4):
    klasor = Path("cv").resolve()
    klasor.mkdir(exist_ok=True)
    resimler = [r.resolve() for r in sorted(Path("veri/images").glob("*/*.jpg"))]
    notlar = []

    for no, kat in enumerate(KATLAR, 1):
        sinav = [r for r in resimler if r.stem.startswith("pano_") and r.stem.split("_")[1] in kat.split()]
        egitim = [r for r in resimler if r not in sinav]
        (klasor / "egitim.txt").write_text("\n".join(map(str, egitim)), encoding="utf-8")
        (klasor / "sinav.txt").write_text("\n".join(map(str, sinav)), encoding="utf-8")
        (klasor / "data.yaml").write_text(
            f"path: {klasor.as_posix()}\ntrain: egitim.txt\nval: sinav.txt\nnames: {SINIFLAR}\n", encoding="utf-8")

        model = YOLO("yolo11n.pt")
        sonuc = model.train(data=str(klasor / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch,
                            project=str(klasor), name=f"kat{no}", **AYARLAR)
        notlar.append(sonuc.box.map50)
        print(f"Kat {no}: eğitim {len(egitim)}, sınav {len(sinav)}, mAP50 {notlar[-1]:.3f}")

    print(f"Ortalama mAP50: {sum(notlar) / len(notlar):.3f}")


if __name__ == "__main__":
    main()
