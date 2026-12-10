"""Bab 2 · Skill 4: ngintip feature map lapisan pertama YOLO26
Jalanin: python skill4_feature_map.py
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

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
lapis1 = model.model.model[0]
print(lapis1)

simpan = {}
def sadap(modul, masuk, keluar):
    simpan["fm"] = keluar.detach()
lapis1.register_forward_hook(sadap)

img.save("kepalan.jpg")
model("kepalan.jpg", verbose=False)

fm = simpan["fm"][0]
print("feature map:", tuple(fm.shape))

fig, ax = plt.subplots(2, 8, figsize=(14, 3.8))
for i, x in enumerate(ax.flat):
    x.imshow(fm[i].cpu(), cmap="magma")
    x.set_title(str(i), fontsize=9)
    x.axis("off")
plt.tight_layout()
plt.savefig("feature_map.png", dpi=150)
plt.show()
