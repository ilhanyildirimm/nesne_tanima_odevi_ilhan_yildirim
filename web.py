"""Basit web arayüzü. Çalıştırma: python web.py"""
from collections import Counter

import gradio as gr

from dataset import oku, panorama_mi
from detect import isle, model_yukle

ADLAR = {"cop_konteyneri": "Çöp konteyneri", "bina": "Bina", "lamba_diregi": "Lamba direği",
         "rogar_kapagi": "Rögar kapağı", "tabela": "Tabela"}
PARCA = 1920   # panorama ekranda okunsun diye 1920 piksellik 4 parça hâlinde gösterilir


def parcala(img):
    img = img[:, :, ::-1]   # OpenCV BGR tutar, ekran RGB ister
    if not panorama_mi(img):
        return [img]
    img = img[800:2720]     # gökyüzünün ve araç tavanının çoğu gösterilmez
    return [img[:, x:x + PARCA] for x in range(0, img.shape[1], PARCA)]


def tespit(dosya):
    if dosya is None:
        raise gr.Error("Önce bir görsel seç.")
    try:
        tespitler, resim = isle(model_yukle(), dosya)
    except (ValueError, OSError) as hata:  # bozuk görsel, yanlış format, eksik model
        raise gr.Error(str(hata))
    sayilar = Counter(ADLAR[t["sinif"]] for t in tespitler)
    ozet = f"{len(tespitler)} nesne bulundu.  " + ",  ".join(f"{ad}: {n}" for ad, n in sayilar.most_common())
    tablo = [[ADLAR[t["sinif"]], f"%{t['guven'] * 100:.0f}", t["metin"]] for t in tespitler]
    return ozet, parcala(oku(resim)), tablo


with gr.Blocks(title="Şehir Nesne Tanıma") as arayuz:
    gr.Markdown("# Şehir Nesne Tanıma")
    dosya = gr.File(label="Görsel seç (jpg, png)", height=120)
    dugme = gr.Button("Tespit et", variant="primary")
    ozet = gr.Textbox(label="Özet")
    resimler = gr.Gallery(label="Sonuç (büyütmek için tıkla)", columns=2, height=1500,
                          object_fit="contain", format="jpeg")
    tablo = gr.Dataframe(headers=["Sınıf", "Güven", "Okunan yazı"], label="Tespitler")
    dugme.click(tespit, dosya, [ozet, resimler, tablo])

if __name__ == "__main__":
    arayuz.launch()
