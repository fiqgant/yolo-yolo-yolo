"""Bab 2 · Skill 3: filter 3x3 dan max pooling bikin sendiri
Jalanin: python skill3_konvolusi_pooling.py
"""
import urllib.request
from PIL import Image
import numpy as np

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
img = foto.crop((828, 105, 1122, 399))
a = np.array(img)

import matplotlib.pyplot as plt

abu = np.array(img.convert("L"), dtype=np.float32)

kernel = np.array([[-1, -1, -1],
                   [-1,  8, -1],
                   [-1, -1, -1]], dtype=np.float32)

def konvolusi(gambar, k):
    h, w = gambar.shape
    hasil = np.zeros((h - 2, w - 2), dtype=np.float32)
    for y in range(h - 2):
        for x in range(w - 2):
            potong = gambar[y:y + 3, x:x + 3]
            hasil[y, x] = np.sum(potong * k)
    return hasil

tepi = konvolusi(abu, kernel)

def max_pool(fm, s=2):
    h = fm.shape[0] // s * s
    w = fm.shape[1] // s * s
    blok = fm[:h, :w].reshape(h // s, s, w // s, s)
    return blok.max(axis=(1, 3))

kecil = max_pool(np.abs(tepi))
print("abu-abu  :", abu.shape)
print("konvolusi:", tepi.shape)
print("pooling  :", kecil.shape)

judul = [f"abu-abu {abu.shape}",
         f"setelah filter {tepi.shape}",
         f"max pooling {kecil.shape}"]
gambar3 = [abu, np.abs(tepi), kecil]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
for x, g, t in zip(ax, gambar3, judul):
    x.imshow(g, cmap="gray")
    x.set_title(t)
    x.axis("off")
plt.tight_layout()
plt.savefig("konvolusi_pooling.png", dpi=150)
plt.show()
