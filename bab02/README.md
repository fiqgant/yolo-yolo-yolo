# Bab 2 · Ternyata Gambar Itu Cuma Angka

| File | Isi |
|---|---|
| `bab02_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `skill1_2_foto_jadi_angka.py` | Foto kepalan dari HaGRID jadi array angka, terus dipisah per channel R, G, B |
| `skill3_konvolusi_pooling.py` | Filter tepi 3×3 dan max pooling 2×2, ditulis pakai loop biasa |
| `skill4_feature_map.py` | Nyadap 16 feature map dari lapisan pertama YOLO26 |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
bentuk array : (294, 294, 3)
tipe data    : uint8
piksel (0,0) : [178 180 175]
piksel tengah: [87 41 29]
potongan 5x5 channel R:
[[150 139 114  77  46]
 [146 135 112  74  47]
 [149 134 109  72  48]
 [145 132 105  66  48]
 [143 130 103  63  49]]

abu-abu  : (294, 294)
konvolusi: (292, 292)
pooling  : (146, 146)

Conv2d(3, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
feature map: (16, 320, 320)
```

Skill 1 sampai 3 cuma ngitung angka dari foto yang sama, jadi hasilnya bakal persis sama di komputer mana pun.
