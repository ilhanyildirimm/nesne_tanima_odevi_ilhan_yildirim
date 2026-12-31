import argparse
import time
from pathlib import Path

from dataset import klasoru_bol, veri_hazirla


def tespit_calistir(girdi, cikti, model_yolu, min_guven):
    from detect import isle, model_yukle

    model = model_yukle(model_yolu)
    girdi = Path(girdi)
    if not girdi.exists():
        raise FileNotFoundError(f"Girdi bulunamadı: {girdi}")
    dosyalar = sorted(girdi.iterdir()) if girdi.is_dir() else [girdi]

    sureler = []
    for yol in dosyalar:
        basla = time.perf_counter()
        try:
            tespitler, _ = isle(model, yol, cikti, min_guven)
        except (ValueError, OSError) as hata:
            print("Atlandı:", hata)
            continue
        sureler.append(time.perf_counter() - basla)
        print(f"{yol.name}: {len(tespitler)} nesne, {sureler[-1]:.2f} sn")
    if sureler:
        print(f"Görsel başına ortalama süre: {sum(sureler) / len(sureler):.2f} sn")


def main():
    p = argparse.ArgumentParser(description="Şehir ortamında nesne tanıma")
    alt = p.add_subparsers(dest="komut", required=True)

    a = alt.add_parser("bol", help="panoramaları karelere böl")
    a.add_argument("--girdi", default="gorseller")
    a.add_argument("--cikti", default="kareler")

    a = alt.add_parser("hazirla", help="eğitim/doğrulama setini oluştur")
    a.add_argument("--kareler", default="kareler")
    a.add_argument("--etiketler", default="etiketler")

    a = alt.add_parser("egit", help="modeli eğit")
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--imgsz", type=int, default=1920)
    a.add_argument("--batch", type=int, default=4)

    a = alt.add_parser("tespit", help="görselde veya klasörde tespit yap")
    a.add_argument("girdi")
    a.add_argument("--cikti", default="output")
    a.add_argument("--model", default="model/best.pt")
    a.add_argument("--guven", type=float, default=0.25)

    args = p.parse_args()
    try:
        if args.komut == "bol":
            klasoru_bol(args.girdi, args.cikti)
        elif args.komut == "hazirla":
            veri_hazirla(args.kareler, args.etiketler)
        elif args.komut == "egit":
            from train import egit
            egit(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
        else:
            tespit_calistir(args.girdi, args.cikti, args.model, args.guven)
    except (FileNotFoundError, NotADirectoryError) as hata:
        raise SystemExit(f"Hata: {hata}")


if __name__ == "__main__":
    main()
