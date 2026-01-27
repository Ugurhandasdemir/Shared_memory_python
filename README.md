# Shared Memory Python 

Bu proje, **kamera frame’lerini `multiprocessing.shared_memory` ile süreçler arasında paylaşır** ve farklı süreçlerde yapılan tespit sonuçlarını yine shared memory üzerinden geri yayınlar.

## Mimari (özet)

- **Üretici (producer)**: `cap.py`
  - Kameradan görüntü alır, `video_frame` adlı shared memory bölgesine **BGR frame** yazar.
  - Aynı anda `detection_data` (YOLO) gibi sonuç shared memory’lerini okuyup ekrana çizer.

- **Tespit (consumer / worker)**:
  - `takiparayuzu.py`, `Takip_arayüz_1.0.py`, `savasan.py`: YOLO ile tespit yapar, sonucu `detection_data` isimli shared memory’ye **JSON** olarak yazar.
  - `kamikaze.py`: QR/karekod tespit eder, sonucu `karekod` isimli shared memory’ye **JSON** olarak yazar.


## Gereksinimler

- Python 3.9+ (öneri)
- OpenCV (`opencv-python`)
- NumPy
- Ultralytics YOLO (`ultralytics`) ve bir model dosyası: `best.pt`
- QR/karekod için:
  - `pyzbar` (+ sistemde `zbar` kütüphanesi gerekebilir)

Örnek kurulum:
```bash
pip install opencv-python numpy ultralytics pyzbar
```

> Jetson / GStreamer kullanımı için OpenCV’nin GStreamer destekli kurulmuş olması gerekir.

## Çalıştırma

### 1) Frame üreticiyi başlat (kamera)
Terminal 1:
```bash
python cap.py
```

Bu süreç `video_frame` shared memory’sini oluşturur ve doldurur.

### 2) YOLO tespit sürecini başlat (birini seç)
Terminal 2 (örnek):
```bash
python takiparayuzu.py
```

Alternatifler:
```bash
python "Takip_arayüz_1.0.py"
python savasan.py
```

### 3) QR/karekod tespiti (opsiyonel)
Terminal 3:
```bash
python kamikaze.py
```

## Çıktı formatları (kısa)

### `detection_data` (YOLO)
JSON içinde tipik alanlar:
- `x1,y1,x2,y2`, `label`
- `center`, `center_box`
- `percentage`, `detected_area`
- `start_time`, `end_time`, `elapsed_time`
- `rectangle_start`, `rectangle_end`

### `karekod` (QR/karekod)
- `karekod_bulundu` (bool)
- `karekod_bilgisi` (str)
- `karekod_koordinatlar` (liste)

## Headless (penceresiz) çalışma

- `savasan.py` ve `kamikaze.py` içinde `HEADLESS_MODE` ile pencere/GUI kapatılabilir.
- `cap.py` şu an pencere açar; headless isteniyorsa `cv2.imshow` kullanılan kısmı koşullu yapmanız gerekir.

## Sık karşılaşılan sorunlar

- **“Shared memory bulunamadı. Lütfen önce cap.py’yi çalıştırın.”**
  - Önce `cap.py` çalışmalı ve doğru shared memory adına yazmalı (`video_frame`).
- **İsim uyuşmazlığı**
  - Bazı dosyalarda `video_frame3` gibi farklı isimler görülebilir; üreticiyle tüketici aynı adı kullanmalı.
- **JSON parse / eski veri**
  - Shared memory’ye JSON yazarken buffer’ın tamamını sıfırlamak daha stabil olur (bazı script’lerde zaten yapılıyor).
- **Model dosyası**
  - `best.pt` çalışma dizininde değilse YOLO yüklenemez; path’i düzeltin.

## Lisans / Notlar

- Bu depo, süreçler arası iletişim için shared memory yaklaşımını örnekler.
- Üretim ortamında daha sağlamlık için: hata yönetimi, zaman aşımı, shared memory boyutlandırma ve tek bir “config” noktası önerilir.
