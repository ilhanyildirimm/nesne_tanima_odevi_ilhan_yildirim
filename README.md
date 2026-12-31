# Sokak Görsellerinde Nesne Tanıma

360° sokak panoramalarında ve normal fotoğraflarda **çöp konteyneri, bina, lamba direği, rögar kapağı ve tabela** bulan, tabelalardaki yazıları okuyan nesne tanıma projesi.

Her görsel için kutuları çizilmiş bir resim ve bir JSON dosyası üretir. Komut satırından ya da web arayüzünden çalışır.

![Örnek çıktı](output/pano_01158_sonuc.jpg)

## Kurulum

Python 3.10 veya üstü gerekir. Ekran kartı şart değildir.

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py tespit gorseller/            # klasördeki bütün görseller
python main.py tespit gorseller/ornek.jpg   # tek görsel
python web.py                               # web arayüzü
```

Sonuçlar `output/` klasörüne yazılır. Bozuk ya da desteklenmeyen dosyalar atlanır, program durmaz.

JSON'daki her nesne:

```json
{
  "gorsel": "pano_01144.jpg",
  "sinif": "tabela",
  "guven": 0.81,
  "x": 1520, "y": 1210, "genislik": 340, "yukseklik": 95,
  "metin": "ECZANESİ",
  "tarih": "2026-12-31 10:15:00"
}
```

`x` ve `y` kutunun sol üst köşesidir. `metin` yalnızca tabelalarda doludur. (Yukarıdaki değerler örnektir.)

## Nasıl çalışıyor?

1. **Bölme:** 7680×3840'lık panorama küçültülürse küçük nesneler kaybolur. Bu yüzden gökyüzü ve araç tavanı çıkarılır, kalan bant 2240×2240'lık 5 örtüşen kareye bölünür. Normal fotoğraflar bölünmeden işlenir.
2. **Tespit:** Her karede YOLO nesneleri bulur. Güveni 0,25'in altındakiler atılır (`--guven` ile değiştirilebilir).
3. **Birleştirme:** İki karede birden bulunan nesnelerin tekrarı NMS ile silinir. Kare kenarında bölünen binalar tek kutu yapılır.
4. **Yazı okuma:** Tabela kutusu kesilip büyütülür ve RapidOCR ile okunur. Sık geçen kelimelerin Türkçe harfleri düzeltilir (INSAAT → İNŞAAT).

| Dosya | Görevi |
|---|---|
| `dataset.py` | Görsel okuma, panoramayı bölme, eğitim setini hazırlama |
| `train.py` | Modeli eğitme |
| `detect.py` | Tespit, birleştirme, çizim, JSON |
| `ocr.py` | Tabela yazılarını okuma |
| `main.py` | Komut satırı |
| `web.py` | Web arayüzü |
| `cross_validation.py` | 5 katlı cross-validation |
| `model/best.pt` | Eğitilmiş model |
| `etiketler/` | 440 görselin YOLO etiketleri |
| `output/` | Örnek sonuçlar |

## Kullanılan teknolojiler

| Teknoloji | Neden? |
|---|---|
| **YOLO11n** (Ultralytics) | Küçük ve hızlı, ekran kartı olmadan da çalışıyor. Az veriyle eğitebilmek için COCO üzerinde önceden eğitilmiş ağırlıklardan başlandı. |
| **RapidOCR** | Aynı tabelalarda EasyOCR'dan belirgin şekilde iyi sonuç verdi. |
| **OpenCV, Pillow** | Görsel işleme. Yazılar Pillow ile yazılıyor, çünkü OpenCV Türkçe karakter çizemiyor. |
| **Gradio** | Web arayüzü |

## Veri seti

| Kaynak | Görsel | Kutu |
|---|---|---|
| Verilen 48 panorama | 240 kare | 1.837 |
| [StreetScouting](https://zenodo.org/records/7564876) | 200 fotoğraf | 1.580 |
| **Toplam** | **440** | **3.417** |

| Sınıf | Verilen panoramalar | StreetScouting |
|---|---|---|
| Çöp konteyneri | 131 | 245 |
| Bina | 881 | 533 |
| Lamba direği | 351 | 243 |
| Rögar kapağı | 92 | 51 |
| Tabela | 382 | 508 |

### Etiketleme süreci

- Etiketleme **CVAT** ile yapıldı, **YOLO 1.1** formatında dışa aktarıldı.
- 240 kare elle etiketlendi ve gözden geçirilerek düzeltildi.
- 200 yeni fotoğrafta konteyner ve direk kutuları veri setinin kendi etiketlerinden, diğerleri ilk eğittiğim modelden taslak olarak alındı. Taslaklar CVAT'ta elle düzeltildi.

Etiketleme kuralları:

- Yarısından fazlası görünen nesne, tam boyutuyla işaretlenir.
- Lamba direği tabandan lambaya kadar tek kutudur.
- Yalnızca yuvarlak rögar kapakları işaretlenir, ızgaralar işaretlenmez.
- Tabela yalnızca dükkan, işletme ve site tabelasıdır. Trafik, yön ve sokak adı levhaları işaretlenmez.

### Eğitim/doğrulama ayrımı ve veri artırma

- Verilen kareler yaklaşık **%80 eğitim (190), %20 doğrulama (50)** olarak ayrıldı. 200 yeni fotoğraf yalnızca eğitimde kullanıldı.
- Eğitim sırasında döndürme, ölçekleme, kaydırma, yatay çevirme, parlaklık/renk değişimi, mozaik ve mixup uygulandı.

### Etiket formatı

Her görselin aynı adlı bir `.txt` dosyası vardır, her satır bir nesnedir:

```
sınıf_no  merkez_x  merkez_y  genişlik  yükseklik
4         0.512300  0.334100  0.081200  0.042700
```

Koordinatlar görsel boyutuna bölünmüş 0–1 arası değerlerdir. Sınıf numaraları: 0 çöp konteyneri, 1 bina, 2 lamba direği, 3 rögar kapağı, 4 tabela.

### Eğitimi tekrarlamak

Verilen panoramaları `gorseller/` klasörüne koyduktan sonra:

```bash
python main.py bol              # panoramaları kareler/ klasörüne böl
python main.py hazirla          # kareler/ ve etiketler/ ile eğitim setini oluştur
python main.py egit             # modeli eğit (ekran kartı önerilir)
python cross_validation.py      # 5 katlı cross-validation
```

StreetScouting fotoğrafları boyutları nedeniyle projeye eklenmedi. Hangi fotoğrafların kullanıldığı `etiketler/streetscouting_kaynak.csv` dosyasında yazıyor. Eğitime katmak için bu fotoğraflar listedeki adlarla `kareler/` klasörüne konur.

## Sonuçlar

Teslim edilen modelin doğrulama setindeki (50 kare, eğitimde görmediği bölgeler) sonucu:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,662 | 0,601 | 0,658 | 0,367 |

### Nasıl ölçüldü?

Ardışık panoramalar aynı sokağı gösteriyor. Rastgele ayrılırsa model sınavda gördüğü sokağı tekrar görür ve not olduğundan yüksek çıkar. Bu yüzden panoramalar **bölgelere göre 5 gruba** ayrıldı ve **5 katlı cross-validation** yapıldı: her seferinde 4 grupla (yaklaşık %80) eğitilip hiç görülmeyen 5. grupla (yaklaşık %20) sınandı. Teslim edilen model de bu 80/20 ayrımlardan ilkiyle eğitildi. StreetScouting fotoğrafları yalnızca eğitimde kullanıldı. Eğitimler Kaggle'da iki ekran kartında paralel yapıldı, `cross_validation.py` aynı işi sırayla yapan sade sürümüdür.

### Ezberleme sorunu ve çözümü

Yalnızca verilen görsellerle eğitilen model, kendi eğitim karelerinde 0,934, görmediği bölgelerde 0,588 mAP50 aldı. Aradaki fark modelin ezberlediğini gösteriyordu. Farklı sokaklardan 200 fotoğraf eklenince, diğer ayarlar aynıyken sınav notu **beş katın beşinde de** yükseldi.

| 5 katın ortalaması | Precision | Recall | mAP50 | Tabela | Eğitim mAP50 | Fark |
|---|---|---|---|---|---|---|
| Yalnız 240 kare | 0,684 | 0,553 | 0,588 | 0,370 | 0,934 | 0,346 |
| + 200 fotoğraf | 0,698 | 0,585 | 0,626 | 0,523 | 0,957 | 0,331 |
| **+ 200 fotoğraf, ezberlemeye karşı ayarlar** | **0,681** | **0,564** | **0,630** | **0,541** | **0,872** | **0,242** |
| + 200 fotoğraf, YOLO26n | 0,734 | 0,611 | 0,641 | 0,491 | 0,953 | 0,312 |

**Seçilen yöntem: ezberlemeye karşı ayarlar.** Son üç satırın mAP50 değerleri birbirine çok yakın (en fazla 0,015 fark), aynı eğitim tekrarlandığında da not bu kadar oynayabiliyor. Bu yüzden üçü berabere sayıldı ve ezberleme farkı en küçük olan seçildi. Tabela notu da en yüksek olan bu.

Kullanılan ayarlar: `mixup=0.15`, `scale=0.7`, `weight_decay=0.001`, `cos_lr=True`, `close_mosaic=20`, `degrees=5`, 100 tur, 1920 piksel. Teslim edilen `model/best.pt`, 1. katta eğitilen modeldir. Kendi sınav bölgesindeki notu 0,658'dir (aynı bölgede yalnız 240 kareyle 0,642), yani kazanç bu bölgede ortalamadan küçüktür.

Her katın sınav sonucu (mAP50):

| Sınav bölgesi | Sınav karesi | Yalnız 240 kare | Seçilen yöntem |
|---|---|---|---|
| Kat 1 | 50 | 0,642 | 0,658 |
| Kat 2 | 45 | 0,485 | 0,536 |
| Kat 3 | 50 | 0,518 | 0,604 |
| Kat 4 | 45 | 0,711 | 0,669 |
| Kat 5 | 50 | 0,586 | 0,681 |
| **Ortalama** | | **0,588** | **0,630** |

Sınıf bazında 5 katın ortalaması (mAP50):

| Sınıf | Yalnız 240 kare | Seçilen yöntem |
|---|---|---|
| Çöp konteyneri | 0,542 | 0,527 |
| Bina | 0,710 | 0,731 |
| Lamba direği | 0,550 | 0,578 |
| Rögar kapağı | 0,770 | 0,772 |
| Tabela | 0,370 | 0,541 |

### Tahmin süresi

Görsel başına ortalama **2,40 sn**.

### OCR doğruluğu

195 okunabilir tabela elle yazılan doğru metinlerle karşılaştırıldı:

| | Doğru okuma |
|---|---|
| EasyOCR | %35 |
| **RapidOCR** | **%72** |
| RapidOCR, Türkçe harfler dahil birebir | %59 |

## Örnek çıktılar

Teslim edilen modelin eğitimde görmediği panoramalardan (ilki sayfanın başında):

![pano_01146](output/pano_01146_sonuc.jpg)

![pano_01145](output/pano_01145_sonuc.jpg)

![pano_01144](output/pano_01144_sonuc.jpg)

![pano_04168](output/pano_04168_sonuc.jpg)

Yazıları okumak için görsele tıklayıp büyütün. JSON dosyaları da `output/` klasöründe.

Bu görsellerde görülen hatalar da var: okul taşıtının arkasındaki yazı tabela sanılmış, bina üstündeki bazı büyük yazılar kaçırılmış, "Silver Hill Park" yazısı "SİLVEN HALL PANK" diye okunmuş.

## Denenen ama kullanılmayanlar

| Deneme | Sonuç |
|---|---|
| Daha büyük model (YOLO11s) | Daha iyi çıkmadı, daha yavaş |
| ADE20K ile ön eğitim | Genel not artmadı, konteyner notu düştü |
| Panoramayı perspektif fotoğrafa çevirme | Belirgin fark bulunamadı, işlem daha uzun sürdü |

## Bilinen sınırlar

- **Not bölgeye göre değişiyor.** Model bazı sokaklarda belirgin şekilde daha iyi.
- **En iyi araçtan çekilmiş görsellerde çalışıyor.** Eğitim görsellerinin tamamı araç üstünden çekildi. Dar sokakta elle çekilmiş dikey fotoğraflarda binaları eksik buluyor, dubaları çöp konteyneri sanabiliyor.
- **Küçük nesneler zor.** Uzaktaki tabela ve rögarların bir kısmı kaçıyor.
- **Ayrı bir test seti yok.** Veri az olduğu için hepsi cross-validation'da kullanıldı. Eğitimin en iyi turu ve yöntem de aynı katlara bakılarak seçildiği için gerçek not biraz daha düşük olabilir.
- **Yapay zeka desteği:** Kod yazımında, taslak etiketlerde ve etiketlerin son kontrolünde (kutuların doğru çizilip çizilmediği gibi) yapay zeka araçlarından yararlanıldı.

## Kaynak

StreetScouting veri seti, CC BY 4.0. Moschos, Charitidis, Doropoulos, Vologiannidis (2023). Data were provided by GRUBLES Project Consortium. 200 fotoğraf seçildi, 1920 piksel genişliğe küçültüldü ve bu projenin sınıflarıyla yeniden etiketlendi.
