# Bab 3 · Kotak-kotak Ajaib

| File | Isi |
|---|---|
| `bab03_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `kotak_tangan.py` | Semua skill dalam satu script: gambar kotak, konversi format, cek pakai Ultralytics, tulis label YOLO |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
ukuran foto: 640 x 695
kepalan   xyxy [63, 81, 227, 247]
          xywh [63, 81, 164, 166]
          yolo [0.226562, 0.235971, 0.25625, 0.238849]
telapak   xyxy [30, 416, 266, 660]
          xywh [30, 416, 236, 244]
          yolo [0.23125, 0.774101, 0.36875, 0.351079]
dua_jari  xyxy [416, 426, 523, 648]
          xywh [416, 426, 107, 222]
          yolo [0.733594, 0.772662, 0.167187, 0.319424]

isi kotak_tangan.txt:
0 0.226562 0.235971 0.25625 0.238849
1 0.23125 0.774101 0.36875 0.351079
2 0.733594 0.772662 0.167187 0.319424
```

Catatan: `xywh` di Ultralytics artinya titik tengah + ukuran, beda sama `xywh` gaya COCO (pojok kiri atas + ukuran).
