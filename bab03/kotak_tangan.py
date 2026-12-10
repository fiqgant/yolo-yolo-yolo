"""Bab 3 · Kotak-kotak Ajaib
Jalanin: python kotak_tangan.py
"""
import urllib.request
from PIL import Image, ImageDraw

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
img = foto.crop((820, 100, 1460, 795))
lebar, tinggi = img.size
print("ukuran foto:", lebar, "x", tinggi)

# kotak yang kita gambar manual, format [x1, y1, x2, y2]
kotak = {"kepalan": [63, 81, 227, 247],
         "telapak": [30, 416, 266, 660],
         "dua_jari": [416, 426, 523, 648]}

gambar = img.copy()
d = ImageDraw.Draw(gambar)
for nama, k in kotak.items():
    d.rectangle(k, outline="#ff5a1f", width=5)
    d.text((k[0] + 6, k[1] + 6), nama, fill="#5b2bd9")
gambar.save("kotak_tangan.jpg")
print("tersimpan: kotak_tangan.jpg")

def xyxy_ke_xywh(k):
    x1, y1, x2, y2 = k
    return [x1, y1, x2 - x1, y2 - y1]

def xyxy_ke_yolo(k, lebar, tinggi):
    x1, y1, x2, y2 = k
    cx = (x1 + x2) / 2 / lebar
    cy = (y1 + y2) / 2 / tinggi
    w = (x2 - x1) / lebar
    h = (y2 - y1) / tinggi
    return [round(v, 6) for v in (cx, cy, w, h)]

for nama, k in kotak.items():
    print(f"{nama:9}", "xyxy", k)
    print(" " * 9, "xywh", xyxy_ke_xywh(k))
    print(" " * 9, "yolo", xyxy_ke_yolo(k, lebar, tinggi))

import torch
from ultralytics.engine.results import Boxes

data = []
for i, k in enumerate(kotak.values()):
    data.append(k + [1.0, i])
b = Boxes(torch.tensor(data), orig_shape=(tinggi, lebar))

torch.set_printoptions(precision=6, sci_mode=False)
print("xywh  (piksel):")
print(b.xywh)
print("xywhn (0 sampai 1):")
print(b.xywhn)

kelas = {"kepalan": 0, "telapak": 1, "dua_jari": 2}

with open("kotak_tangan.txt", "w") as f:
    for nama, k in kotak.items():
        cx, cy, w, h = xyxy_ke_yolo(k, lebar, tinggi)
        f.write(f"{kelas[nama]} {cx} {cy} {w} {h}\n")
print(open("kotak_tangan.txt").read())

for baris in open("kotak_tangan.txt"):
    c, cx, cy, w, h = baris.split()
    cx = float(cx)
    if cx < 1 / 3:
        zona = "kiri"
    elif cx > 2 / 3:
        zona = "kanan"
    else:
        zona = "TENGAH"
    print(f"kelas {c}: x tengah = {cx} -> {zona}")
