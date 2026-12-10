# Bab 8 · Ngajarin Model di Colab

| File | Isi |
|---|---|
| `bab08_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4. Pilih runtime **T4 GPU** dulu |
| `latih_gestur.py` | Semua skill dalam satu script: bikin dataset Bab 7, training YOLO26n, simpan grafik, coba di foto empat tangan |

Setelan: `epochs=30`, `imgsz=384`, `batch=32`, `seed=0`, mulai dari `yolo26n.pt`.

Hasil di Colab (Tesla T4, ultralytics 8.4.231), 30 epoch dalam 0,278 jam:

```
data val: precision 0.998  recall 0.997  mAP50 1.0  mAP50-95 0.859
kepalan   P 1.000  R 1.000  mAP50-95 0.825
telapak   P 1.000  R 0.995  mAP50-95 0.896
dua_jari  P 0.994  R 0.995  mAP50-95 0.855
```

Foto empat tangan (Skill 4):

```
dua_jari 0.92 [409, 395, 528, 628]
telapak 0.92 [29, 385, 268, 637]
kepalan 0.92 [59, 52, 230, 230]
telapak 0.9 [385, 0, 570, 258]
dua_jari 0.78 [385, 0, 571, 264]
```

Dua tebakan terakhir sama-sama di tangan empat jari, gestur yang ga pernah diajarin.

Angka bisa beda tipis tiap training walaupun `seed` sama.
