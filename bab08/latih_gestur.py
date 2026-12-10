"""Bab 8 · Ngajarin Model di Colab
Butuh GPU (CUDA). Jalanin: python latih_gestur.py
"""
import torch
print("GPU:", torch.cuda.get_device_name(0))

# Bikin ulang dataset Bab 7 (kode sama persis)
import urllib.request, zipfile, collections
import os, random, shutil
import pandas as pd

url = ("https://huggingface.co/datasets/cj-mills/"
       "hagrid-sample-30k-384p/resolve/main/"
       "hagrid-sample-30k-384p.zip")
urllib.request.urlretrieve(url, "hagrid.zip")
zipfile.ZipFile("hagrid.zip").extractall("hagrid")
akar = "hagrid/hagrid-sample-30k-384p/"
df = pd.read_parquet(akar + "annotations_df.parquet")

GESTUR = {"fist": "kepalan", "palm": "telapak",
          "peace": "dua_jari"}
ada = df["labels"].apply(
    lambda l: any(g in GESTUR for g in l))
pilih = df[ada]

orang = sorted(pilih["user_id"].unique())
random.seed(0)
random.shuffle(orang)
a, b = int(0.8 * len(orang)), int(0.9 * len(orang))
grup = {}
for i, u in enumerate(orang):
    if i < a:
        grup[u] = "train"
    elif i < b:
        grup[u] = "val"
    else:
        grup[u] = "test"

KELAS = list(GESTUR)    # 0 fist, 1 palm, 2 peace
folder = akar + "hagrid_30k/train_val_"
for nama, r in pilih.iterrows():
    g = grup[r["user_id"]]
    kls = [l for l in r["labels"] if l in GESTUR][0]
    os.makedirs(f"data/{g}/images", exist_ok=True)
    os.makedirs(f"data/{g}/labels", exist_ok=True)
    asal = f"{folder}{kls}/{nama}.jpg"
    shutil.copy(asal, f"data/{g}/images/{nama}.jpg")
    baris = []
    for kotak, l in zip(r["bboxes"], r["labels"]):
        if l in GESTUR:
            x, y, w, h = kotak
            cx, cy = x + w / 2, y + h / 2
            baris.append(f"{KELAS.index(l)} {cx:.6f} "
                         f"{cy:.6f} {w:.6f} {h:.6f}")
    with open(f"data/{g}/labels/{nama}.txt", "w") as f:
        f.write("\n".join(baris))

open("data/data.yaml", "w").write(
    f"path: {os.path.abspath('data')}\n"
    "train: train/images\nval: val/images\n"
    "test: test/images\n"
    "names: [kepalan, telapak, dua_jari]\n")
for g in ["train", "val", "test"]:
    n = len(os.listdir(f"data/{g}/images"))
    print(f"{g:5} {n} foto")

from ultralytics import YOLO

model = YOLO("yolo26n.pt")
hasil = model.train(data="data/data.yaml",
                    epochs=30, imgsz=384, batch=32,
                    seed=0, project=os.path.abspath("latih"),
                    name="gestur", exist_ok=True)

import pandas as pd
import matplotlib.pyplot as plt

log = pd.read_csv("latih/gestur/results.csv")
log.columns = log.columns.str.strip()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for k, w in [("train/box_loss", "#ff5a1f"),
             ("val/box_loss", "#5b2bd9")]:
    ax[0].plot(log["epoch"], log[k], color=w, lw=3,
               label=k)
ax[0].set_xlabel("epoch")
ax[0].legend()
ax[1].plot(log["epoch"], log["metrics/mAP50-95(B)"],
           color="#1d1a24", lw=3)
ax[1].set_xlabel("epoch")
ax[1].set_title("mAP50-95 (val)")
plt.savefig("grafik_training.png", dpi=150)
m = log.iloc[-1]
print("mAP50    :", round(m["metrics/mAP50(B)"], 3))
print("mAP50-95 :", round(m["metrics/mAP50-95(B)"], 3))

import urllib.request
from PIL import Image

url = ("https://raw.githubusercontent.com/hukenovs/"
       "hagrid/master/images/gestures.png")
urllib.request.urlretrieve(url, "gestures.png")
foto = Image.open("gestures.png").convert("RGB")
foto.crop((820, 128, 1460, 768)).save("empat.jpg")

ku = YOLO("latih/gestur/weights/best.pt")
r = ku("empat.jpg", verbose=False)[0]
k = r.boxes
for b, c, s in zip(k.xyxy, k.cls, k.conf):
    print(r.names[int(c)], round(float(s), 2),
          b.int().tolist())
Image.fromarray(r.plot()[:, :, ::-1]).save("hasil_empat.jpg")
