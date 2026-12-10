"""Bab 7 · Pinjam Tangan Orang Lain Dulu
Jalanin: python siapin_dataset.py
Hasilnya folder data/ (train, val, test), data/data.yaml, dan cek_label.jpg.
"""
import urllib.request, zipfile
import pandas as pd

url = ("https://huggingface.co/datasets/cj-mills/"
       "hagrid-sample-30k-384p/resolve/main/"
       "hagrid-sample-30k-384p.zip")
urllib.request.urlretrieve(url, "hagrid.zip")
zipfile.ZipFile("hagrid.zip").extractall("hagrid")

akar = "hagrid/hagrid-sample-30k-384p/"
df = pd.read_parquet(akar + "annotations_df.parquet")
print("jumlah foto:", len(df))
print(df.iloc[0])

import collections

GESTUR = {"fist": "kepalan", "palm": "telapak",
          "peace": "dua_jari"}
ada = df["labels"].apply(
    lambda l: any(g in GESTUR for g in l))
pilih = df[ada]

hitung = collections.Counter(
    g for l in pilih["labels"] for g in l)
print("foto dipilih :", len(pilih))
print("jumlah orang :", pilih["user_id"].nunique())
for g, n in hitung.most_common():
    print(f"  {g:10} {n} kotak")

import os, random, shutil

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

for g in ["train", "val", "test"]:
    n = len(os.listdir(f"data/{g}/images"))
    print(f"{g:5} {n} foto")

from PIL import Image, ImageDraw, ImageOps

open("data/data.yaml", "w").write(
    f"path: {os.path.abspath('data')}\n"
    "train: train/images\nval: val/images\n"
    "test: test/images\n"
    "names: [kepalan, telapak, dua_jari]\n")

warna = ["#ff5a1f", "#5b2bd9", "#c6f432"]
foto = sorted(os.listdir("data/train/images"))[:8]
kanvas = Image.new("RGB", (4 * 160, 2 * 160))
for i, f in enumerate(foto):
    img = Image.open(f"data/train/images/{f}")
    W, H = img.size
    d = ImageDraw.Draw(img)
    txt = f"data/train/labels/{f[:-4]}.txt"
    for b in open(txt).read().splitlines():
        k, cx, cy, w, h = map(float, b.split())
        x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
        x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
        d.rectangle([x1, y1, x2, y2],
                    outline=warna[int(k)], width=8)
    img = ImageOps.pad(img, (160, 160), color="#1d1a24")
    kanvas.paste(img, (i % 4 * 160, i // 4 * 160))
kanvas.save("cek_label.jpg")
print("kolase disimpan: cek_label.jpg")
