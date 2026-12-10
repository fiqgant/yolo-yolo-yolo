# Bab 7 · Pinjam Tangan Orang Lain Dulu

| File | Isi |
|---|---|
| `bab07_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `siapin_dataset.py` | Semua skill dalam satu script: download HaGRID versi mini, ambil tiga gestur, bagi per orang, tulis label YOLO dan `data.yaml` |

Butuh `pandas` dan `pyarrow` (buat baca file `.parquet`). Di Colab udah ada.

Hasil yang keluar di Colab:

```
jumlah foto: 31833
foto dipilih : 5273
jumlah orang : 2644
  palm       1770 kotak
  peace      1769 kotak
  fist       1734 kotak
  no_gesture 1135 kotak
train 4185 foto
val   562 foto
test  526 foto
```

Kelas: `0 kepalan` (fist), `1 telapak` (palm), `2 dua_jari` (peace). Tangan `no_gesture` sengaja ga dikasih label.

Data: HaGRID (Kapitanov dkk., 2024), versi mini 384p dari [cj-mills/hagrid-sample-30k-384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p). Lisensi CC BY-SA 4.0.
