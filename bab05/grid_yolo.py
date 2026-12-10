"""Bab 5 · Sekali Lihat Langsung Tahu
Jalanin: python grid_yolo.py
"""
import urllib.request
from PIL import Image, ImageDraw

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
img = foto.crop((820, 128, 1460, 768))   # 640x640
img.save("empat_tangan.jpg")

kepalan = [63, 53, 227, 219]   # label Bab 3, naik 28
cx = (kepalan[0] + kepalan[2]) / 2
cy = (kepalan[1] + kepalan[3]) / 2
baris, kolom = int(cy // 32), int(cx // 32)
print("sel per sisi:", 640 // 32)
print("titik tengah:", cx, cy)
print("sel kepalan: baris", baris, "kolom", kolom)

gambar = img.copy()
d = ImageDraw.Draw(gambar)
for i in range(0, 641, 32):
    d.line([(i, 0), (i, 640)], fill="#c6f432", width=2)
    d.line([(0, i), (640, i)], fill="#c6f432", width=2)
x, y = kolom * 32, baris * 32
d.rectangle([x, y, x + 32, y + 32],
            outline="#ff5a1f", width=5)
gambar.save("grid.jpg")

import torch, numpy as np
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
net = model.model.eval()
net.model[-1].end2end = False   # kepala lama, semua sel

x = torch.tensor(np.array(img)).permute(2, 0, 1)
x = x[None].float() / 255
with torch.no_grad():
    out = net(x)[0][0]
print("bentuk output:", tuple(out.shape))
print("grid:", [640 // s for s in (8, 16, 32)])
print("total sel:", 80 * 80 + 40 * 40 + 20 * 20)

kotak, kelas = out[:4], out[4:]
i = 6400 + 1600 + baris * 20 + kolom   # sel kepalan
print("kotak (cx, cy, w, h):",
      [round(float(v)) for v in kotak[:, i]])
top = kelas[:, i].argsort(descending=True)[:3]
for k in top:
    nama = model.names[int(k)]
    print(nama, round(float(kelas[k, i]), 3))

skor = kelas.max(0).values
print("sel yakin > 0.25:", int((skor > 0.25).sum()))

import matplotlib.pyplot as plt

ukuran = [(80, 0), (40, 6400), (20, 8000)]
fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
for a, (g, mulai) in zip(ax, ukuran):
    peta = skor[mulai:mulai + g * g].reshape(g, g)
    a.imshow(img)
    a.imshow(peta, extent=(0, 640, 640, 0), alpha=0.6,
             vmin=0, vmax=1, cmap="magma")
    a.set_title(f"grid {g}x{g}, max {peta.max():.2f}")
    a.axis("off")
plt.savefig("peta_keyakinan.png", dpi=100)
print("tersimpan: grid.jpg, peta_keyakinan.png")
