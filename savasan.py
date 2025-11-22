import os
HEADLESS_MODE = True  # Ekran penceresi kapalı çalışmak için
if HEADLESS_MODE:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
else:
    os.environ["GDK_BACKEND"] = "x11"
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["DISPLAY"] = ":0"

# Görüntüyü göstermeden çalışma modu
HEADLESS_MODE = True  # Bu değeri True yaparak görüntü pencerelerini kapatabilirsiniz

import cv2
import numpy as np
from multiprocessing import shared_memory
from ultralytics import YOLO
import time
import json
import atexit  # Program çıkışında temizlik için
import sys

# Video settings (cap.py ile aynı değerleri kullanmalıyız)
width, height = 640, 480
channels = 3
frame_size = width * height * channels

model_path = "best.pt"
model = YOLO(model_path)
center = (width // 2, height // 2)
total_area = width * height 

rectangle_start = (int(width / 4), int(height / 10))
rectangle_end   = (int(width * 3 / 4), int(height - height / 10))

writer = None
if not HEADLESS_MODE:
    writer = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), 20, (width, height))

# Shared memory için global değişkenler
shm = None
shm_detection = None
cleanup_called = False  # Prevent double cleanup

def cleanup():
    global shm, shm_detection, writer, cleanup_called
    if cleanup_called:
        return
    cleanup_called = True

    print("Temizlik yapılıyor...")

    if writer is not None:
        try:
            writer.release()
        except:
            pass

    # Video frame shared memory için hiçbir işlem yapmıyoruz,
    # çünki bu shared memory cap.py tarafından yönetiliyor.
    # if shm is not None:
    #     try:
    #         shm.close()
    #         shm = None
    #         print("Video frame shared memory closed")
    #     except Exception as e:
    #         print(f"Error closing video frame shared memory: {e}")

    if shm_detection is not None:
        try:
            detection_memory_temp = shm_detection
            shm_detection = None
            detection_memory_temp.close()
            detection_memory_temp.unlink()
            print("Detection shared memory unlinked")
        except Exception as e:
            print(f"Error unlinking detection shared memory: {e}")

    cv2.destroyAllWindows()
    print("Program düzgün şekilde kapatıldı")
    
atexit.register(cleanup)
# Detection bilgilerini paylaşmak için shared memory
detection_data_size = 1024  # JSON verisini tutmak için yeterli bir boyut

def create_detection_memory():
    global shm_detection
    try:
        # Eğer varsa mevcut shared memory'i temizlemeyi dene
        try:
            temp_shm = shared_memory.SharedMemory(name="detection_data")
            temp_shm.close()
            temp_shm.unlink()
            print("Mevcut detection shared memory temizlendi")
            time.sleep(0.2)  # Temizleme için biraz zaman tanı
        except FileNotFoundError:
            # Sorun değil, zaten böyle bir memory yok
            pass
        except Exception as e:
            print(f"Mevcut detection shared memory temizlenirken hata: {e}")
        
        # Yeni shared memory oluştur
        shm_detection = shared_memory.SharedMemory(create=True, size=detection_data_size, name="detection_data")
        print("Detection shared memory başarıyla oluşturuldu")
        return True
    except Exception as e:
        print(f"Shared memory oluşturma hatası: {e}")
        return False

def calculate_elapsed_time(start_time, current_detected):
    if current_detected:
        elapsed_time = time.time() - start_time
    else:
        elapsed_time = 0
    return start_time, elapsed_time

def update_detection_data(data):
    """Tespit verilerini shared memory'e yazar"""
    if shm_detection is None:
        return
        
    try:
        json_data = json.dumps(data)
        json_bytes = json_data.encode()
        # Önce buffer'ı temizle
        shm_detection.buf[:] = b'\x00' * detection_data_size
        # Sonra veriyi yaz
        shm_detection.buf[:len(json_bytes)] = json_bytes
    except Exception as e:
        print(f"Tespit verisi yazma hatası: {e}")

def wait_for_video_frame(max_attempts=20):
    """Video frame shared memory'nin hazır olmasını bekle"""
    from multiprocessing import resource_tracker  # içeri alıyoruz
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
    global shm, cleanup_called
    
    cleanup_called = False  # Reset cleanup flag
    
    # Create detection shared memory
    if not create_detection_memory():
        print("Failed to create detection shared memory. Exiting.")
        return
    
    try:
        # Wait for the video frame shared memory
        shm = wait_for_video_frame(max_attempts=20)  # Increased timeout
        if shm is None:
            print("Could not access video frame. Is cap.py running?")
            return
        
        if not HEADLESS_MODE:
            cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
        
        start_time = None
        end_time = None
        
        while True:
            try:
                # Shared memory'den frame'i oku
                frame = np.ndarray((height, width, channels), dtype=np.uint8, buffer=shm.buf)
                cframe = frame.copy()
        
                results = model(cframe)
                current_detected = False
        
                detection_info = {
                    "center": {"x": center[0], "y": center[1]},
                    "rectangle_start": {"x": rectangle_start[0], "y": rectangle_start[1]},
                    "rectangle_end": {"x": rectangle_end[0], "y": rectangle_end[1]}
                }
        
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        confidence = box.conf[0]
                        class_id = int(box.cls[0])
                        label = f"{model.names[class_id]} {confidence:.2f}"
        
                        center_box = ((x1 + x2) // 2, (y1 + y2) // 2)
                        detected_area = (x2 - x1) * (y2 - y1)
                        percentage = (detected_area / total_area) * 100
        
                        # Tespit bilgilerini güncelle
                        detection_info.update({
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "label": label,
                            "center_box": {"x": center_box[0], "y": center_box[1]},
                            "percentage": float(percentage)
                        })
                        
                        if percentage > 6:
                            if (rectangle_start[0] < x1 < rectangle_end[0] and
                                rectangle_start[1] < y1 < rectangle_end[1] and
                                rectangle_start[0] < x2 < rectangle_end[0] and 
                                rectangle_start[1] < y2 < rectangle_end[1]):
                                current_detected = True
                                break 
                    if current_detected:
                        break 
        
                if not current_detected:
                    if start_time is not None:
                        end_time = time.time()
                        start_time = None
                    elapsed_time = 0
                else:
                    if start_time is None:
                        start_time = time.time()
                    elapsed_time = time.time() - start_time if start_time else 0
        
                start_time_formatted = time.strftime("%H:%M:%S", time.gmtime(start_time)) if start_time is not None else "N/A"
                end_time_formatted = time.strftime("%H:%M:%S", time.gmtime(end_time)) if end_time is not None else "N/A"
        
                # Tespit bilgilerine zamanları da ekle
                detection_info.update({
                    "start_time": start_time_formatted,
                    "end_time": end_time_formatted,
                    "elapsed_time": float(elapsed_time)
                })
                
                # Tespit verilerini güncelle
                update_detection_data(detection_info)
        
                # Headless modda çalışırken kontrol noktası
                print(f"İşleniyor: Tespit: {current_detected}, Süre: {elapsed_time:.2f}s", end="\r")
                
                if not HEADLESS_MODE and writer is not None:
                    writer.write(frame)
                
                # Sleep ekleyerek işlemciyi rahatlatma
                time.sleep(0.01)
            except (BrokenPipeError, BufferError):
                print("\nShared memory connection lost. Exiting.")
                break
                
    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu")
    except Exception as e:
        print(f"\nHata oluştu: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Don't call cleanup() explicitly - atexit will handle it
        pass

if __name__ == "__main__":
    main()