import urllib.request
from PIL import Image
from ultralytics import YOLO

# foto contoh dari dataset publik HaGRID (Kapitanov dkk., 2024, lisensi CC BY-SA 4.0)
url = "https://raw.githubusercontent.com/hukenovs/hagrid/master/images/gestures.png"
urllib.request.urlretrieve(url, "gestures.png")
g = Image.open("gestures.png").convert("RGB")
g.crop((828, 105, 1122, 399)).save("kepalan.jpg")
g.crop((828, 498, 1122, 790)).save("telapak.jpg")
g.crop((1148, 498, 1442, 790)).save("dua_jari.jpg")

cls = YOLO("yolo26n-cls.pt")
det = YOLO("yolo26n.pt")
for f in ["kepalan.jpg", "telapak.jpg", "dua_jari.jpg"]:
    r = cls(f, verbose=False)[0]
    d = det(f, verbose=False)[0]
    print(f, "| KLASIFIKASI:", r.names[r.probs.top1], round(float(r.probs.top1conf), 2),
          "| DETEKSI:", [(d.names[int(b.cls)], round(float(b.conf), 2)) for b in d.boxes])
