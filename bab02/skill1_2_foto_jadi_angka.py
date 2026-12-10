"""Bab 2 · Skill 1 dan 2: foto jadi angka, pisahin channel
Jalanin: python skill1_2_foto_jadi_angka.py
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

print("bentuk array :", a.shape)
print("tipe data    :", a.dtype)
print("piksel (0,0) :", a[0, 0])
print("piksel tengah:", a[147, 147])
print("potongan 5x5 channel R:")
print(a[140:145, 140:145, 0])

import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
ax[0].imshow(a)
ax[0].set_title("asli (RGB)")
warna = [("R", "Reds"), ("G", "Greens"), ("B", "Blues")]
for i, (nama, cmap) in enumerate(warna):
    ax[i + 1].imshow(a[:, :, i], cmap=cmap)
    ax[i + 1].set_title(f"channel {nama}")
for x in ax:
    x.axis("off")
plt.tight_layout()
plt.savefig("channel_rgb.png", dpi=150)
plt.show()
