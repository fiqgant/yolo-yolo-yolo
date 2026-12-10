# Bab 4 · Kotaknya Pas Ga Nih?

| File | Isi |
|---|---|
| `bab04_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `iou_nms.py` | Semua skill dalam satu script: fungsi IoU, koreksi tebakan YOLO26, matiin NMS, NMS buatan sendiri |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
1.0
0.0
0.742
person 0.89 [30, 420, 269, 691]
person 0.86 [387, 26, 570, 298]
person 0.85 [62, 82, 230, 298]
person 0.76 [395, 427, 527, 692]
kepalan   IoU terbaik = 0.742
telapak   IoU terbaik = 0.862
dua_jari  IoU terbaik = 0.674
iou=1.0: 47 kotak
iou=0.7: 5 kotak
kepala NMS-free: 5 kotak
[0.83, 0.82, 0.7, 0.64, 0.36]
sebelum NMS: 47 kotak
sesudah NMS: 5 kotak
```

Catatan: YOLO26 punya dua kepala. Bawaan Ultralytics 8.4.231 pakai kepala yang butuh NMS. Kepala NMS-free dipilih pakai `nms=False` (Skill 3, di foto ini hasilnya 5 kotak, satu dobel di telapak).
