"""Bab 9: uji model gestur di data test.
Jalanin di Colab (T4 GPU) atau komputer ber-GPU: python uji_gestur.py
Kalau folder data/ dan latih/ dari Bab 8 udah ada, bagian dataset dan training bisa dilewati."""
import os
from ultralytics import YOLO

BEST = "/content/latih/gestur/weights/best.pt"
if not os.path.exists(BEST):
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
        "path: /content/data\n"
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
                        seed=0, project="/content/latih",
                        name="gestur", exist_ok=True)

# --- Skill 1 ---
ku = YOLO("/content/latih/gestur/weights/best.pt")
uji = ku.val(data="data/data.yaml", split="test",
             project="/content/uji", name="test",
             exist_ok=True, verbose=False)
print("precision :", round(uji.box.mp, 3))
print("recall    :", round(uji.box.mr, 3))
print("mAP50     :", round(uji.box.map50, 3))
print("mAP50-95  :", round(uji.box.map, 3))
# --- Skill 2 ---
for i, n in uji.names.items():
    p, r, m50, m = uji.box.class_result(i)
    print(f"{n:9} P {p:.3f}  R {r:.3f}",
          f"mAP50-95 {m:.3f}")
# --- Skill 3 ---
import pandas as pd

uji25 = ku.val(data="data/data.yaml", split="test",
               conf=0.25, project="/content/uji",
               name="conf25", exist_ok=True,
               verbose=False)
cm = uji25.confusion_matrix.matrix.astype(int)
nama = list(uji.names.values()) + ["latar"]
tabel = pd.DataFrame(cm, index=nama, columns=nama)
tabel.index.name = "tebakan/asli"
print(tabel)

# --- Skill 4 ---
import os
from PIL import Image

nama = ku.names
salah = []
for f in sorted(os.listdir("data/test/images")):
    txt = open(f"data/test/labels/{f[:-4]}.txt").read()
    asli = sorted(int(c) for c in txt.split()[::5])
    r = ku(f"data/test/images/{f}", verbose=False)[0]
    tebak = sorted(int(c) for c in r.boxes.cls)
    if tebak != asli:
        salah.append(r)
        print("asli :", [nama[i] for i in asli])
        print("tebak:", [nama[i] for i in tebak])
print(len(salah), "foto ga cocok dari 526")

kanvas = Image.new("RGB", (2 * 260, 260), "white")
for i, r in enumerate(salah[:2]):
    b = r.boxes.xyxy
    x1, y1 = b[:, :2].min(0).values.tolist()
    x2, y2 = b[:, 2:].max(0).values.tolist()
    g = Image.fromarray(r.plot(line_width=1)[..., ::-1])
    g = g.crop((x1 - 70, y1 - 70, x2 + 70, y2 + 70))
    kanvas.paste(g.resize((250, 250)), (i * 260 + 5, 5))
kanvas.save("salah.jpg")

# --- Skill 5 ---
foto = sorted(os.listdir("data/test/images"))
for batas in (0.25, 0.5, 0.6, 0.7):
    beda = 0
    for f in foto:
        lbl = f"data/test/labels/{f[:-4]}.txt"
        asli = open(lbl).read().split()[::5]
        asli = sorted(int(c) for c in asli)
        r = ku(f"data/test/images/{f}", conf=batas,
               verbose=False)[0]
        tebak = sorted(int(c) for c in r.boxes.cls)
        beda += tebak != asli
    print(f"conf {batas}: {beda} foto ga cocok")
