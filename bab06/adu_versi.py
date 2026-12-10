"""Bab 6 · YOLO dari Masa ke Masa
Jalanin: python adu_versi.py
"""
import urllib.request
from PIL import Image
from ultralytics import YOLO

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
img = foto.crop((820, 128, 1460, 768))
img.save("empat_tangan.jpg")

nama = ["yolov5nu", "yolov8n", "yolov10n",
        "yolo11n", "yolo12n", "yolo26n"]
model = {}
for n in nama:
    model[n] = YOLO(n + ".pt")
    m = model[n].model
    jml = sum(p.numel() for p in m.parameters())
    print(f"{n:9} {jml / 1e6:.2f} juta parameter")

for n, m in model.items():
    r = m("empat_tangan.jpg", verbose=False)[0]
    kelas = {r.names[int(c)] for c in r.boxes.cls}
    jml, conf = len(r.boxes), r.boxes.conf.mean()
    print(f"{n:9} {jml} kotak, conf {conf:.2f},",
          ", ".join(sorted(kelas)))

import time

for n, m in model.items():
    m("empat_tangan.jpg", verbose=False)   # pemanasan
    mulai = time.time()
    for _ in range(10):
        m("empat_tangan.jpg", verbose=False)
    ms = (time.time() - mulai) / 10 * 1000
    print(f"{n:9} {ms:6.1f} ms per foto")

for n, m in model.items():
    kepala = m.model.model[-1]
    bebas = getattr(kepala, "one2one_cv2", None)
    print(f"{n:9}", "punya kepala NMS-free"
          if bebas is not None else "cuma pakai NMS")
