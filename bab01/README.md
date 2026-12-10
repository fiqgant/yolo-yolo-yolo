# Bab 1 · Lah, Komputer Bisa Lihat?

| File | Isi |
|---|---|
| `bab01_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 3 |
| `skill2_tiga_model.py` | Satu foto bus dikasih ke model klasifikasi, deteksi, dan segmentasi |
| `skill3_foto_tangan.py` | Tiga foto tangan dari HaGRID dikasih ke model bawaan |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
KLASIFIKASI: minibus 0.52
DETEKSI: bus 0.88 [0, 230, 803, 751]
DETEKSI: person 0.87 [49, 398, 240, 902]
DETEKSI: person 0.86 [223, 405, 345, 861]
DETEKSI: person 0.85 [670, 394, 810, 879]
DETEKSI: person 0.66 [0, 553, 60, 871]
SEGMENTASI: jumlah mask = 5

kepalan.jpg  | KLASIFIKASI: Band_Aid 0.62 | DETEKSI: [('person', 0.59)]
telapak.jpg  | KLASIFIKASI: Band_Aid 0.3  | DETEKSI: [('person', 0.81)]
dua_jari.jpg | KLASIFIKASI: Band_Aid 0.42 | DETEKSI: [('person', 0.53)]
```

Kalau versi library beda, angkanya bisa geser dikit. Bentuk jawabannya tetap sama.
