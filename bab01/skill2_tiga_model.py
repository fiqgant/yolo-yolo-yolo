from ultralytics import YOLO

foto = "https://ultralytics.com/images/bus.jpg"

# 1) klasifikasi: satu label buat satu gambar
cls = YOLO("yolo26n-cls.pt")
r = cls(foto, verbose=False)[0]
print("KLASIFIKASI:", r.names[r.probs.top1], round(float(r.probs.top1conf), 2))

# 2) deteksi: label + kotak buat tiap objek
det = YOLO("yolo26n.pt")
r = det(foto, verbose=False)[0]
for b in r.boxes:
    print("DETEKSI:", r.names[int(b.cls)], round(float(b.conf), 2), [round(v) for v in b.xyxy[0].tolist()])
r.save("hasil_deteksi.jpg")

# 3) segmentasi: label + kotak + bentuk persis (mask)
seg = YOLO("yolo26n-seg.pt")
r = seg(foto, verbose=False)[0]
print("SEGMENTASI: jumlah mask =", len(r.masks))
r.save("hasil_segmentasi.jpg")
