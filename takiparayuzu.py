import cv2
from ultralytics import YOLO
import numpy as np
import time
import json
from multiprocessing import shared_memory

class Detection:
    def __init__(self):
        model_path = "best.pt"
        self.model = YOLO(model_path)
        self.width = 640
        self.height = 480
        self.channels = 3
        self.frame_size = self.width * self.height * self.channels
        self.center = (self.width // 2, self.height // 2)
        self.total_area = self.width * self.height
        self.rectangle_start = (int(self.width / 4), int(self.height / 10))
        self.rectangle_end = (int(self.width * 3 / 4), int(self.height - self.height / 10))
        self.writer = cv2.VideoWriter("output.avi", cv2.VideoWriter_fourcc(*"XVID"), 20, (self.width, self.height))
        
        # Detection data için shared memory oluştur
        self.detection_data = {
            'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0,
            'label': '',
            'center': {'x': 0, 'y': 0},
            'center_box': {'x': 0, 'y': 0},
            'detected_area': 0,
            'percentage': 0.0,
            'start_time': '',
            'end_time': '',
            'elapsed_time': 0,
            'rectangle_start': {'x': 0, 'y': 0},
            'rectangle_end': {'x': 0, 'y': 0}
        }
        
        try:
            self.shm_detection = shared_memory.SharedMemory(
                create=True, 
                name="detection_data", 
                size=2048
            )
        except FileExistsError:
            self.shm_detection = shared_memory.SharedMemory(name="detection_data")

    def update_shared_memory(self):
        json_data = json.dumps(self.detection_data).encode()
        self.shm_detection.buf[:len(json_data)] = json_data

    @staticmethod
    def calculate_elapsed_time(start_time, is_detected):
        if is_detected:
            if start_time is None:
                start_time = time.time()
            elapsed_time = int(time.time() - start_time)
        else:
            start_time = None
            elapsed_time = 0
        return start_time, elapsed_time

    def object_detection(self):
        try:
            shm_obj = shared_memory.SharedMemory(name="video_frame")
        except FileNotFoundError:
            print("Shared memory bulunamadı. Lütfen önce cap.py'yi çalıştırın.")
            return

        start_time = None
        end_time = None

        try:
            while True:
                frame = np.ndarray((self.height, self.width, self.channels), dtype=np.uint8, buffer=shm_obj.buf)
                if frame.size == 0 or not frame.any():
                    print("Geçersiz frame verisi!")
                    break

                frame_copy = frame.copy()
                try:
                    results = self.model(frame_copy, conf=0.45, iou=0.2, verbose=False)
                except KeyboardInterrupt:
                    print("KeyboardInterrupt yakalandı, çıkılıyor...")
                    break

                current_detected = False

                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        label = f"{self.model.names[class_id]} {confidence:.2f}"

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                        center_box = ((x1 + x2) // 2, (y1 + y2) // 2)
                        cv2.circle(frame, center_box, 1, (0, 0, 255), 2)
                        cv2.line(frame, self.center, center_box, (0, 255, 0), 2)

                        detected_area = (x2 - x1) * (y2 - y1)
                        percentage = (detected_area / self.total_area) * 100

                        self.detection_data.update({
                            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                            'label': label,
                            'center': {'x': self.center[0], 'y': self.center[1]},
                            'center_box': {'x': center_box[0], 'y': center_box[1]},
                            'detected_area': detected_area,
                            'percentage': percentage,
                            'rectangle_start': {'x': self.rectangle_start[0], 'y': self.rectangle_start[1]},
                            'rectangle_end': {'x': self.rectangle_end[0], 'y': self.rectangle_end[1]}
                        })

                        if percentage > 6 and \
                           (self.rectangle_start[0] < x1 < self.rectangle_end[0] and
                            self.rectangle_start[1] < y1 < self.rectangle_end[1] and
                            self.rectangle_start[0] < x2 < self.rectangle_end[0] and
                            self.rectangle_start[1] < y2 < self.rectangle_end[1]):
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
                    start_time, elapsed_time = self.calculate_elapsed_time(start_time, current_detected)

                start_time_formatted = time.strftime("%H:%M:%S", time.gmtime(start_time)) if start_time else "N/A"
                end_time_formatted = time.strftime("%H:%M:%S", time.gmtime(end_time)) if end_time else "N/A"

                self.detection_data.update({
                    'start_time': start_time_formatted,
                    'end_time': end_time_formatted,
                    'elapsed_time': elapsed_time
                })

                self.update_shared_memory()

                cv2.putText(frame, f"Alan: {self.detection_data['percentage']:.2f}%", (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, f"Start: {start_time_formatted}", (10, 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, f"End: {end_time_formatted}", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, f"Detection Time: {elapsed_time}s", (10, 175),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.rectangle(frame, self.rectangle_start, self.rectangle_end, (255, 0, 0), 2)
                self.writer.write(frame)
        except Exception as e:
            print(f"Hata oluştu: {e}")
        finally:
            self.writer.release()
            cv2.destroyAllWindows()
            shm_obj.close()
            self.shm_detection.close()
            try:
                self.shm_detection.unlink()
            except Exception:
                pass
if __name__ == "__main__":
    detection = Detection()
    detection.object_detection()