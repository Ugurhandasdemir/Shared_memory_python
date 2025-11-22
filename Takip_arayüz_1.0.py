import os
# GTK hatası için backend ayarı
os.environ["GDK_BACKEND"] = "x11"

import cv2
import numpy as np
from multiprocessing import shared_memory
from ultralytics import YOLO
import time
import json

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

writer = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), 20, (width, height))

# Detection bilgilerini paylaşmak için shared memory
detection_data_size = 1024  # JSON verisini tutmak için yeterli bir boyut
try:
    # Eğer varsa mevcut shared memory'i temizle
    try:
        temp_shm = shared_memory.SharedMemory(name="detection_data")
        temp_shm.close()
        temp_shm.unlink()
    except:
        pass
    # Yeni shared memory oluştur
    shm_detection = shared_memory.SharedMemory(create=True, size=detection_data_size, name="detection_data")
except Exception as e:
    print(f"Shared memory oluşturma hatası: {e}")

def calculate_elapsed_time(start_time, current_detected):
    if current_detected:
        elapsed_time = time.time() - start_time
    else:
        elapsed_time = 0
    return start_time, elapsed_time

def update_detection_data(data):
    """Tespit verilerini shared memory'e yazar"""
    try:
        json_data = json.dumps(data)
        json_bytes = json_data.encode()
        shm_detection.buf[:len(json_bytes)] = json_bytes
    except Exception as e:
        print(f"Tespit verisi yazma hatası: {e}")

try:
    # Var olan shared memory'ye bağlan
    shm = shared_memory.SharedMemory(name="video_frame3")
    
    while True:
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

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                center_box = ((x1 + x2) // 2, (y1 + y2) // 2)
                cv2.circle(frame, center_box, 1, (0, 0, 255), 2)
                cv2.line(frame, center, center_box, (0, 255, 0), 2)

                detected_area = (x2 - x1) * (y2 - y1)
                percentage = (detected_area / total_area) * 100

                cv2.putText(frame, f"Alan: {percentage:.2f}%", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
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
            if 'start_time' in locals():
                end_time = time.time()
                start_time = None
            elapsed_time = 0
        else:
            if 'start_time' not in locals():
                start_time = time.time()
            start_time, elapsed_time = calculate_elapsed_time(start_time, current_detected)

        start_time_formatted = time.strftime("%H:%M:%S", time.gmtime(start_time)) if 'start_time' in locals() and start_time else "N/A"
        end_time_formatted = time.strftime("%H:%M:%S", time.gmtime(end_time)) if 'end_time' in locals() and 'end_time' in locals() else "N/A"

        cv2.putText(frame, f"Detection Time: {elapsed_time:.2f}s", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, time.ctime(), (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.putText(frame, f"Start: {start_time_formatted}", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, f"End: {end_time_formatted}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(frame, f"Detection Time: {elapsed_time:.2f}s", (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        cv2.rectangle(frame, rectangle_start, rectangle_end, (255, 0, 0), 2)

        # Tespit bilgilerine zamanları da ekle
        detection_info.update({
            "start_time": start_time_formatted,
            "end_time": end_time_formatted,
            "elapsed_time": float(elapsed_time)
        })
        
        # Tespit verilerini güncelle
        update_detection_data(detection_info)

        writer.write(frame)
        cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
        cv2.imshow("Frame", frame)
            
        # 'q' tuşuna basılınca çık
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    # Temizlik işlemleri
    cv2.destroyAllWindows()
    writer.release()
    shm.close()
    # Shared memory cleanup
    shm_detection.close()
    shm_detection.unlink()
    print("Program düzgün şekilde kapatıldı")