import re

import cv2
from rapidocr import RapidOCR

EN_AZ_YUKSEKLIK = 100   # küçük tabelalar bu yüksekliğe büyütülür
KENAR = 20              # yazı kenara yapışık kalmasın diye eklenen boşluk

# Model Türkçe harflerin nokta ve çengelini bazen kaçırıyor. Tabelalarda sık geçen,
# noktasız yazılınca başka anlama gelmeyen kelimeler burada düzeltilir.
TURKCE = {k.translate(str.maketrans("ÇĞİÖŞÜ", "CGIOSU")): k for k in """
SİTESİ SATIŞ OFİSİ İNŞ İNŞAAT İŞLERİ KOLEJİ SAĞLIK EĞİTİM ÖZEL ÖĞRENCİ OKULU LİSESİ İLKOKULU
BELEDİYESİ MAHALLESİ SOKAĞI CADDESİ ÇARŞI ÇOCUK GİYİM KUAFÖR GÜZELLİK DİŞ KLİNİĞİ ECZANESİ
ELEKTRİK MÜHENDİSLİK MİMARLIK MÜZİK TİCARET ŞTİ ŞİRKETİ DİZAYN GAYRİMENKUL YATIRIM MEDİKAL
BÖREKÇİSİ KÖFTE DÖNER PİDE KÜNEFE TATLI ÇİĞ CİĞER KOKOREÇ PASTANESİ BÜFE ÇAY ÜRÜNLERİ İNDİRİM
GİRİŞİ ÇIKIŞI BÜYÜK YENİLİYORUZ AÇILIYOR VİLLALARI ŞOK BİM FİLE MİGROS
""".split()}

_okuyucu = None


def okuyucu_getir():
    global _okuyucu
    if _okuyucu is None:
        _okuyucu = RapidOCR(params={"Global.log_level": "critical", "Global.text_score": 0.5,
                                    "Det.limit_type": "min", "Det.limit_side_len": 160})
    return _okuyucu


def hazirla(img):
    """Küçük tabelayı büyütür ve çevresine boşluk ekler."""
    oran = min(6, max(1, EN_AZ_YUKSEKLIK / img.shape[0]))
    img = cv2.resize(img, None, fx=oran, fy=oran, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(img, KENAR, KENAR, KENAR, KENAR, cv2.BORDER_REPLICATE)


def temizle(metin):
    """Gereksiz karakterleri siler, büyük harfe çevirir, Türkçe harfleri düzeltir."""
    metin = metin.translate(str.maketrans("íÍúÚčČ", "iİüÜğĞ"))   
    metin = re.sub(r"[^A-Za-z0-9ÇĞİÖŞÜçğıöşü.&'\s-]", " ", metin)
    metin = metin.replace("i", "İ").replace("ı", "I").upper()
    kelimeler = [TURKCE.get(k, k) for k in metin.split()]
    metin = " ".join(kelimeler).strip(" .-'&")
    return metin if len(re.sub(r"\W", "", metin)) > 1 else ""


def oku(img):
    sonuc = okuyucu_getir()(hazirla(img))
    metinler, guvenler = sonuc.txts or [], sonuc.scores or []
    puan = sum(len(m) * g for m, g in zip(metinler, guvenler))
    return temizle(" ".join(metinler)), puan


def tabela_oku(kirpik):
    if kirpik.size == 0:
        return ""
    adaylar = [kirpik]
    if kirpik.shape[0] > 1.8 * kirpik.shape[1]:   # yan çevrilmiş tabela
        adaylar += [cv2.rotate(kirpik, cv2.ROTATE_90_CLOCKWISE),
                    cv2.rotate(kirpik, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    return max((oku(a) for a in adaylar), key=lambda s: s[1])[0]
