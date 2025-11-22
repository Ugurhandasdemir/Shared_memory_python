import os

# Görüntüyü göstermeden çalışma modu
HEADLESS_MODE = True  # Ekran penceresi kapalı çalışmak için
if HEADLESS_MODE:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
else:
    os.environ["GDK_BACKEND"] = "x11"
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["DISPLAY"] = ":0"

import pyzbar.pyzbar
import cv2
import numpy as np
from multiprocessing import shared_memory, resource_tracker
import time
import json
import atexit  # Program çıkışında temizlik için
import sys

# Video settings (cap.py ile aynı değerleri kullanmalıyız)
width, height = 640, 480
channels = 3
frame_size = width * height * channels

# Küresel değişkenler
karekod_bilgisi = None  # Tespit edilen karekod içeriği
karekod_bulundu = False  # Karekod bulunup bulunmadığını kontrol eder
karekod_points = None    # Karekodun köşe koordinatları

# Shared memory için global değişkenler
shm = None
shm_karekod = None
cleanup_called = False  # Prevent double cleanup

# Video yakalama için
writer = None
if not HEADLESS_MODE:
    writer = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), 20, (width, height))

def karekod_tespit(frame):
    """
    Bir frame'de QR/barkod tespit eder
    Args:
        frame: İşlenecek görüntü
    Returns:
        (bool, str, list): Tespit durumu, tespit edilen içerik ve koordinatlar
    """
    global karekod_bilgisi, karekod_bulundu, karekod_points
    
    decoded_objects = pyzbar.pyzbar.decode(frame)
    
    if decoded_objects:
        obj = decoded_objects[0]  # İlk tespit edilen kodu kullan
        karekod_bilgisi = obj.data.decode('utf-8')
        karekod_bulundu = True
        
        # Polygon köşe noktalarını kaydet
        points = obj.polygon
        if points:
            # Point nesnelerini tuple listesine dönüştür (JSON için)
            karekod_points = [(p.x, p.y) for p in points]
            print(f"Karekod Bulundu: {karekod_bilgisi}, Koordinatlar: {karekod_points}")
            
            # Tespit edilen karekodun çevresini çiz
            for i in range(len(points)):
                cv2.line(frame, tuple(points[i]), tuple(points[(i + 1) % len(points)]), (0, 255, 0), 3)
        
        return karekod_bulundu, karekod_bilgisi, karekod_points
    
    karekod_points = None
    return False, None, None

def cleanup():
    global shm, shm_karekod, writer, cleanup_called
    if cleanup_called:
        return
    cleanup_called = True

    print("Temizlik yapılıyor...")

    if writer is not None:
        try:
            writer.release()
        except:
            pass

    # Video frame shared memory için kapatma yapmıyoruz,
    # çünkü bu shared memory cap.py tarafından yönetiliyor.
    if shm is not None:
        try:
            shm.close()
            shm = None
            print("Video frame shared memory closed")
        except Exception as e:
            print(f"Error closing video frame shared memory: {e}")

    if shm_karekod is not None:
        try:
            detection_memory_temp = shm_karekod
            shm_karekod = None
            detection_memory_temp.close()
            detection_memory_temp.unlink()
            print("Karekod shared memory unlinked")
        except Exception as e:
            print(f"Error unlinking karekod shared memory: {e}")

    cv2.destroyAllWindows()
    print("Program düzgün şekilde kapatıldı")
    
atexit.register(cleanup)

# Detection bilgilerini paylaşmak için shared memory
karekod_size = 1024  # JSON verisini tutmak için yeterli bir boyut

def create_detection_memory():
    global shm_karekod
    try:
        # Eğer varsa mevcut shared memory'i temizlemeyi dene
        try:
            temp_shm = shared_memory.SharedMemory(name="karekod")
            temp_shm.close()
            temp_shm.unlink()
            print("Mevcut karekod shared memory temizlendi")
            time.sleep(0.2)  # Temizleme için biraz zaman tanı
        except FileNotFoundError:
            # Sorun değil, zaten böyle bir memory yok
            pass
        except Exception as e:
            print(f"Mevcut karekod shared memory temizlenirken hata: {e}")
        
        # Yeni shared memory oluştur
        shm_karekod = shared_memory.SharedMemory(create=True, size=karekod_size, name="karekod")
        print("Karekod shared memory başarıyla oluşturuldu")
        return True
    except Exception as e:
        print(f"Shared memory oluşturma hatası: {e}")
        return False

def update_karekod(data):
    """Tespit verilerini shared memory'e yazar"""
    if shm_karekod is None:
        return
        
    try:
        json_data = json.dumps(data)
        json_bytes = json_data.encode()
        # Önce buffer'ı temizle
        shm_karekod.buf[:] = b'\x00' * karekod_size
        # Sonra veriyi yaz
        shm_karekod.buf[:len(json_bytes)] = json_bytes
    except Exception as e:
        print(f"Tespit verisi yazma hatası: {e}")

def wait_for_video_frame(max_attempts=20):
    """Video frame shared memory'nin hazır olmasını bekle"""
    attempts = 0
    while attempts < max_attempts:
        try:
            # Bağlanıp resource tracker kaydını kaldırıyoruz:
            shm_tmp = shared_memory.SharedMemory(name="video_frame")
            resource_tracker.unregister(shm_tmp._name, 'shared_memory')
            print("Video frame shared memory'ye başarıyla bağlanıldı")
            return shm_tmp
        except FileNotFoundError:
            print(f"Video frame shared memory bekleniyor... ({attempts+1}/{max_attempts})")
            time.sleep(1)
            attempts += 1
        except Exception as e:
            print(f"Shared memory'ye bağlanma hatası: {e}")
            time.sleep(1)
            attempts += 1
    
    print("Video frame shared memory'ye erişilemedi. Cap.py çalışıyor mu?")
    return None

def main():
    global shm, cleanup_called, karekod_bilgisi, karekod_bulundu, karekod_points
    
    cleanup_called = False  # Reset cleanup flag
    karekod_bilgisi = None
    karekod_bulundu = False
    karekod_points = None
    
    # Create detection shared memory
    if not create_detection_memory():
        print("Failed to create karekod shared memory. Exiting.")
        return
    
    try:
        # Wait for the video frame shared memory
        shm = wait_for_video_frame(max_attempts=20) 
        if shm is None:
            print("Could not access video frame. Is cap.py running?")
            return
        
        if not HEADLESS_MODE:
            cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
        
        fps_timer = time.time()
        frames_count = 0
        
        while True:
            try:
                # Shared memory'den frame'i oku
                frame = np.ndarray((height, width, channels), dtype=np.uint8, buffer=shm.buf)
                cframe = frame.copy()  # işlem için kopyasını al

                # Karekod tespiti yap
                detected, code, points = karekod_tespit(cframe)
                
                # FPS hesapla
                frames_count += 1
                if time.time() - fps_timer >= 1.0:
                    fps = frames_count / (time.time() - fps_timer)
                    print(f"FPS: {fps:.2f}")
                    frames_count = 0
                    fps_timer = time.time()
                
                # Tespit verilerini güncelle
                detection_info = {
                    "karekod_bulundu": karekod_bulundu,
                    "karekod_bilgisi": karekod_bilgisi if karekod_bilgisi else "",
                    "karekod_koordinatlar": karekod_points if karekod_points else []
                }
                update_karekod(detection_info)
                
                if not HEADLESS_MODE:
                    cv2.imshow("Frame", cframe)
                    if writer is not None:
                        writer.write(cframe)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                
                # Sleep ekleyerek işlemciyi rahatlatma
                time.sleep(0.01)
                
            except (BrokenPipeError, BufferError) as e:
                print(f"\nShared memory connection lost: {e}. Exiting.")
                break
                
    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu")
    except Exception as e:
        print(f"\nHata oluştu: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # atexit ile cleanup çağrılacak
        pass

if __name__ == "__main__":
    main()