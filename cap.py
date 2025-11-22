import os
os.environ["GDK_BACKEND"] = "x11"
import cv2
import numpy as np
import threading
from multiprocessing import shared_memory, resource_tracker
import json
import platform
import atexit
import time

# Video settings
width, height = 640, 480
channels = 3
frame_size = width * height * channels

# Shared Memory
shm = None

def gstreamer_pipeline(
    sensor_id=0,
    width=640,
    height=480,
    framerate=30,
    flip_method=0
):
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), "
        f"width={width}, height={height}, "
        f"format=NV12, framerate={framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, format=BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=BGR ! "
        f"appsink"
    )


def create_shared_memory():
    global shm
    try:
        try:
            shm = shared_memory.SharedMemory(name="video_frame")
            print("Mevcut video frame shared memory bulundu, kullanılıyor.")
            return shm
        except FileNotFoundError:
            pass
        
        shm = shared_memory.SharedMemory(create=True, size=frame_size, name="video_frame")
        print("Yeni video frame shared memory oluşturuldu.")
        # Resource tracker uyarısını engellemek için:
        resource_tracker.unregister(shm._name, 'shared_memory')
        return shm
        
    except Exception as e:
        print(f"Shared memory oluşturma hatası: {e}")
        return None
    
def cleanup():
    global shm
    print("Cleaning up cap.py resources...")
    if shm is not None:
        try:
            shm.close()
            # Unlink yapılmıyor; diğer süreçlerin erişim sağlaması için.
            print("Video frame shared memory kapatıldı")
        except Exception as e:
            print(f"Error closing shared memory: {e}")

atexit.register(cleanup)


class CameraStream:
    def __init__(self, src=0):
        self.use_gstreamer = False

        self.cap = cv2.VideoCapture(gstreamer_pipeline(), cv2.CAP_GSTREAMER)
        self.use_gstreamer = True


        self.running = True
        self.frame = np.zeros((height, width, channels), dtype=np.uint8)
        self.detection_data = None
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.resize(frame, (width, height))
                self.frame = frame
                # Shared memory'e kopyala
                if shm is not None:
                    try:
                        shm_frame = np.ndarray((height, width, channels), dtype=np.uint8, buffer=shm.buf)
                        np.copyto(shm_frame, frame)
                        self.read_detection_data()  # Detection verilerini oku
                    except Exception as e:
                        print(f"Shared memory write error: {e}")

    def read(self):
        return self.frame

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        if self.cap.isOpened():
            self.cap.release()

    def read_detection_data(self):
        try:
            shm_detection = shared_memory.SharedMemory(name="detection_data")
            data_bytes = bytes(shm_detection.buf[:])
            data_str = data_bytes.decode().split('\x00')[0]
            if data_str:
                self.detection_data = json.loads(data_str)
            shm_detection.close()
        except Exception as e:
            self.detection_data = None

    def draw_detection_info(self, frame):
        if self.detection_data is None:
            return
        
        cv2.putText(frame, "ATA AIT Simurg", (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Tespit kutusu
        if all(key in self.detection_data for key in ['x1', 'y1', 'x2', 'y2']):
            x1 = self.detection_data['x1']
            y1 = self.detection_data['y1']
            x2 = self.detection_data['x2']
            y2 = self.detection_data['y2']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            if 'label' in self.detection_data:
                cv2.putText(frame, self.detection_data['label'], 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Merkez çizgisi
        if all(key in self.detection_data for key in ['center', 'center_box']):
            center_pt = (self.detection_data['center']['x'], self.detection_data['center']['y'])
            center_box = (self.detection_data['center_box']['x'], self.detection_data['center_box']['y'])
            cv2.circle(frame, center_box, 1, (0, 0, 255), 2)
            cv2.line(frame, center_pt, center_box, (0, 255, 0), 2)

        # Alan ve süre bilgileri
        cv2.putText(frame, f"Alan: {self.detection_data.get('percentage', 0):.2f}%", 
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Start: {self.detection_data.get('start_time', 'N/A')}", 
                    (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"End: {self.detection_data.get('end_time', 'N/A')}", 
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Detection Time: {self.detection_data.get('elapsed_time', 0)}s", 
                    (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Hedef dikdörtgeni
        if all(key in self.detection_data for key in ['rectangle_start', 'rectangle_end']):
            rect_start = (self.detection_data['rectangle_start']['x'], 
                          self.detection_data['rectangle_start']['y'])
            rect_end = (self.detection_data['rectangle_end']['x'], 
                        self.detection_data['rectangle_end']['y'])
            cv2.rectangle(frame, rect_start, rect_end, (255, 0, 0), 2)

def main():
    camera = None
    try:
        # Shared memory oluştur
        shared_mem = create_shared_memory()
        if shared_mem is None:
            print("Failed to create shared memory. Exiting.")
            return
        
        cv2.namedWindow("Frame", cv2.WINDOW_NORMAL)
        camera = CameraStream(0)
        
        while True:
            frame = camera.read()
            if frame is None:
                continue
            
            camera.draw_detection_info(frame)
            
            cv2.imshow("Frame", frame)
            cv2.resizeWindow("Frame", width, height)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
    except Exception as e:
        print(f"Hata oluştu: {str(e)}")
        
    finally:
        if camera:
            camera.stop()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()