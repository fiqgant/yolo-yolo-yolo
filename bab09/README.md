# Bab 9 · Kok Kepalan Dikira Dua Jari?

| File | Isi |
|---|---|
| `bab09_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 5. Pilih runtime **T4 GPU** dulu. Tiga sel pertama ngulang Bab 7 dan 8 (dataset + training) |
| `uji_gestur.py` | Semua skill dalam satu script. Dataset dan training dilewati kalau `best.pt` dari Bab 8 udah ada |

Hasil di Colab (Tesla T4, ultralytics 8.4.231), data test 526 foto:

```
precision 0.996  recall 0.998  mAP50 1.0  mAP50-95 0.86
kepalan   P 0.998  R 1.000  mAP50-95 0.836
telapak   P 0.996  R 0.995  mAP50-95 0.895
dua_jari  P 0.994  R 0.999  mAP50-95 0.848
```

Confusion matrix di `conf=0.25` (baris = tebakan, kolom = asli):

```
              kepalan  telapak  dua_jari  latar
kepalan           173        0         0      0
telapak             0      187         0      2
dua_jari            0        1       165      0
latar               0        0         0      0
```

Foto yang ga cocok (Skill 4 dan 5):

```
conf 0.25: 2 foto ga cocok
conf 0.5: 4 foto ga cocok
conf 0.6: 5 foto ga cocok
conf 0.7: 9 foto ga cocok
```

Dua foto di conf 0.25 sama-sama telapak jari rapat yang dapet kotak tambahan `dua_jari` (conf 0.48 dan 0.54).

Angka bisa beda tipis kalau training ulang.
