# Bab 6 · YOLO dari Masa ke Masa

| File | Isi |
|---|---|
| `bab06_praktikum.ipynb` | Notebook Colab, Skill 1 sampai 4 |
| `adu_versi.py` | Semua skill dalam satu script: enam versi YOLO nano (v5, v8, v10, 11, 12, 26) diadu di foto yang sama |

Hasil yang keluar di Colab (ultralytics 8.4.231, CPU):

```
yolov5nu  2.65 juta parameter
yolov8n   3.16 juta parameter
yolov10n  2.78 juta parameter
yolo11n   2.62 juta parameter
yolo12n   2.60 juta parameter
yolo26n   2.57 juta parameter
yolov5nu  4 kotak, conf 0.69, person
yolov8n   5 kotak, conf 0.55, person, toothbrush
yolov10n  3 kotak, conf 0.70, person
yolo11n   4 kotak, conf 0.75, person
yolo12n   4 kotak, conf 0.66, person
yolo26n   4 kotak, conf 0.84, person
yolov5nu   403.5 ms per foto
yolov8n    204.4 ms per foto
yolov10n   259.8 ms per foto
yolo11n    170.6 ms per foto
yolo12n    219.3 ms per foto
yolo26n    156.4 ms per foto
yolov5nu  cuma pakai NMS
yolov8n   cuma pakai NMS
yolov10n  punya kepala NMS-free
yolo11n   cuma pakai NMS
yolo12n   cuma pakai NMS
yolo26n   punya kepala NMS-free
```

Angka kecepatan beda-beda tiap kali dijalanin (CPU Colab dipakai bareng). Di percobaan pertama yolov5nu 205.8 ms.
