# YOLO YOLO YOLO: Pokoknya Deteksi Objek

Kode praktikum buku ajar **YOLO YOLO YOLO: Pokoknya Deteksi Objek**.
Tiap bab punya folder sendiri. Isinya notebook Colab yang siap jalan, plus versi script `.py`-nya.

## Cara pakai

1. Buka [Google Colab](https://colab.research.google.com).
2. Pilih **File > Open notebook > GitHub**, tempel link repo ini, lalu pilih notebook bab yang mau dicoba.
3. Klik ▶ di tiap sel dari atas ke bawah.

Mau jalan di laptop sendiri? Bisa juga:

```bash
pip install -r requirements.txt
python bab01/skill2_tiga_model.py
```

## Isi

| Folder | Isi |
|---|---|
| `bab01/` | Bab 1 · Lah, Komputer Bisa Lihat? Klasifikasi, deteksi, segmentasi |
| `bab02/` | Bab 2 · Ternyata Gambar Itu Cuma Angka. Piksel, RGB, konvolusi, pooling, feature map |
| `bab03/` | Bab 3 · Kotak-kotak Ajaib. Format kotak xyxy, xywh, YOLO, file label |
| `bab04/` | Bab 4 · Kotaknya Pas Ga Nih? IoU, NMS, batas conf dan iou |
| `bab05/` | Bab 5 · Sekali Lihat Langsung Tahu: grid, 8400 tebakan, anchor-free, skor kelas, peta keyakinan |
| `bab06/` | Bab 6 · YOLO dari Masa ke Masa: sejarah keluarga YOLO, adu enam versi nano |
| `bab07/` | Bab 7 · Pinjam Tangan Orang Lain Dulu: dataset HaGRID, tiga gestur, bagi train/val/test per orang, label YOLO, `data.yaml` |
| `bab08/` | Bab 8 · Ngajarin Model di Colab: training YOLO26n di GPU T4, epoch, transfer learning, grafik loss dan mAP |
| `bab09/` | Bab 9 · Kok Kepalan Dikira Dua Jari?: precision, recall, mAP, confusion matrix, nyari foto yang salah ditebak |
| `DAFTAR_PUSTAKA.md` | Daftar pustaka seluruh buku |

## Versi yang dipakai

Semua kode diuji di Google Colab (CPU) dengan `ultralytics==8.4.231` dan model YOLO26 nano (`yolo26n`).

## Sumber data

Foto tangan diambil dari dataset [HaGRID](https://github.com/hukenovs/hagrid) (Kapitanov dkk., 2024), lisensi turunan CC BY-SA 4.0.
