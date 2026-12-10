# Bab 5 · Sekali Lihat Langsung Tahu

| File | Isi |
|---|---|
| `bab05_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `grid_yolo.py` | Semua skill dalam satu script: foto jadi grid, output mentah YOLO26, isi satu sel, peta keyakinan (disimpan ke `grid.jpg` dan `peta_keyakinan.png`) |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
sel per sisi: 20
titik tengah: 145.0 136.0
sel kepalan: baris 4 kolom 4
bentuk output: (84, 8400)
grid: [80, 40, 20]
total sel: 8400
kotak (cx, cy, w, h): [145, 163, 165, 214]
person 0.88
cat 0.0
potted plant 0.0
sel yakin > 0.25: 40
```

Catatan: biar semua 8400 tebakan kelihatan, Skill 2 pastiin pakai kepala YOLO26 yang butuh NMS (`end2end = False`). Kepala ini juga bawaan Ultralytics 8.4.231.
