"""Bab 4 · Kotaknya Pas Ga Nih?
Jalanin: python iou_nms.py
"""
import urllib.request
from PIL import Image

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
img = foto.crop((820, 100, 1460, 795))
img.save("tiga_tangan.jpg")

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    irisan = max(0, x2 - x1) * max(0, y2 - y1)
    luas_a = (a[2] - a[0]) * (a[3] - a[1])
    luas_b = (b[2] - b[0]) * (b[3] - b[1])
    gabungan = luas_a + luas_b - irisan
    return irisan / gabungan

label = [63, 81, 227, 247]      # kotak kepalan dari Bab 3
print(iou(label, label))
print(iou(label, [400, 400, 500, 500]))
print(round(iou(label, [62, 82, 230, 298]), 3))

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
r = model("tiga_tangan.jpg", verbose=False)[0]
tebakan = r.boxes.xyxy.round().int().tolist()
conf = r.boxes.conf.tolist()
kelas = r.boxes.cls.int().tolist()
for k, c, n in zip(tebakan, conf, kelas):
    print(r.names[n], round(c, 2), k)

label = {"kepalan": [63, 81, 227, 247],
         "telapak": [30, 416, 266, 660],
         "dua_jari": [416, 426, 523, 648]}
for nama, k in label.items():
    skor = [iou(k, t) for t in tebakan]
    print(f"{nama:9} IoU terbaik = {max(skor):.3f}")

for iou_batas in [1.0, 0.7]:
    r = model("tiga_tangan.jpg", verbose=False,
              conf=0.05, iou=iou_batas)[0]
    print(f"iou={iou_batas}: {len(r.boxes)} kotak")

r = model("tiga_tangan.jpg", verbose=False,
          conf=0.05, iou=1.0)[0]
r.save("sebelum_nms.jpg", labels=False, conf=False)

bebas = YOLO("yolo26n.pt")      # model baru
r2 = bebas("tiga_tangan.jpg", verbose=False, nms=False)[0]
print("kepala NMS-free:", len(r2.boxes), "kotak")
print([round(float(s), 2) for s in r2.boxes.conf])

def nms(kotak, skor, batas=0.7):
    urut = list(range(len(skor)))
    urut.sort(key=lambda i: skor[i], reverse=True)
    simpan = []
    while urut:
        juara = urut.pop(0)
        simpan.append(juara)
        urut = [i for i in urut
                if iou(kotak[juara], kotak[i]) <= batas]
    return simpan

semua = r.boxes.xyxy.tolist()
skor = r.boxes.conf.tolist()
hasil = nms(semua, skor)
print("sebelum NMS:", len(semua), "kotak")
print("sesudah NMS:", len(hasil), "kotak")
for i in hasil:
    nama = r.names[int(r.boxes.cls[i])]
    k = [round(v) for v in semua[i]]
    print(nama, round(skor[i], 2), k)
