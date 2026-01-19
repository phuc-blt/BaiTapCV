import cv2
import os
import numpy as np
import mediapipe as mp
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from collections import OrderedDict
from scipy.spatial import distance as dist
from skimage import feature


DATA_DIR = "data"
MODEL_PATH = "model.yml"


mp_face_detection = mp.solutions.face_detection
recognizer = cv2.face.LBPHFaceRecognizer_create()


class CentroidTracker:
    def __init__(self):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.labels = OrderedDict()
        self.disappeared = OrderedDict()


    def register(self, centroid, label):
        self.objects[self.nextObjectID] = centroid
        self.labels[self.nextObjectID] = label
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1


    def update(self, rects, new_labels=None):
        if len(rects) == 0:
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1
            return self.objects, self.labels


        inputCentroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + w / 2.0)
            cY = int(y + h / 2.0)
            inputCentroids[i] = (cX, cY)


        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                label = new_labels[i] if new_labels else ("Unknown", 100.0)
                self.register(inputCentroids[i], label)
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())


            D = dist.cdist(np.array(objectCentroids), inputCentroids)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]


            usedRows = set()
            usedCols = set()


            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > 100:
                    continue


                objectID = objectIDs[row]
                self.objects[objectID] = inputCentroids[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)


            unusedRows = set(range(D.shape[0])) - usedRows
            unusedCols = set(range(D.shape[1])) - usedCols


            if D.shape[0] >= D.shape[1]:
                for row in unusedRows:
                    objectID = objectIDs[row]
                    self.disappeared[objectID] += 1
            else:
                for col in unusedCols:
                    label = new_labels[col] if new_labels else ("Unknown", 100.0)
                    self.register(inputCentroids[col], label)


        return self.objects, self.labels


def detect_faces_mediapipe(image, detector, score_thresh=0.5):
    h, w, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = detector.process(image_rgb)


    boxes = []
    if results.detections:
        for detection in results.detections:
            score = detection.score[0]
            if score < score_thresh:
                continue
            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)
            x = max(0, x)
            y = max(0, y)
            bw = min(w - x, bw)
            bh = min(h - y, bh)
            boxes.append((x, y, bw, bh))
    return boxes


def compute_frequency_descriptor(roi_gray):
    """
    Phân tích miền tần số - CHỈ dùng chỉ số này vì đơn giản và hiệu quả
    """
    roi = cv2.resize(roi_gray, (128, 128))
    
    f = np.fft.fft2(roi)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift)
    
    h, w = roi.shape
    cy, cx = h // 2, w // 2
    
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # Chỉ tính tần số cao
    r_low = 15  # Tăng từ 10 lên 15 để bỏ qua vùng DC rộng hơn
    r_high = min(cx, cy)
    
    low_mask = dist_from_center <= r_low
    high_mask = (dist_from_center > r_low) & (dist_from_center <= r_high)
    
    low_energy = magnitude_spectrum[low_mask].sum()
    high_energy = magnitude_spectrum[high_mask].sum()
    total_energy = low_energy + high_energy + 1e-6
    
    high_ratio = high_energy / total_energy
    
    return high_ratio


def detect_spoof_simple(roi_gray, freq_thresh=0.55, debug=False):
    """
    Phương pháp đơn giản CHỈ dùng frequency analysis
    NỚI LỎNG ngưỡng để giảm false positive
    
    freq_thresh: Tăng từ 0.45 → 0.55 (chỉ đánh dấu spoof khi TỰ TIN cao)
    """
    high_ratio = compute_frequency_descriptor(roi_gray)
    
    is_spoof = high_ratio > freq_thresh
    
    if debug:
        print(f"[DEBUG] High Freq Ratio: {high_ratio:.4f} | Spoof: {is_spoof}")
    
    return is_spoof, high_ratio


class FaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face detect")
        
        self.cap = cv2.VideoCapture(0)
        self.detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        
        self.mode = None
        self.user_id = 1
        self.sample_count = 0
        self.max_samples = 50
        self.conf_threshold = 70.0
        
        # Anti-spoofing - NỚI LỎNG ngưỡng mặc định
        self.enable_antispoofing = True
        self.freq_threshold = 0.55  # Tăng từ 0.45 lên 0.55
        self.debug_mode = False
        
        self.tracker = CentroidTracker()
        self.names = {}


        self.setup_ui()
        self.update_frame()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)


    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)


        # Video display
        video_frame = ttk.LabelFrame(main_frame, text="Camera", padding="5")
        video_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.video_label = tk.Label(video_frame, bg="black", width=640, height=480)
        self.video_label.pack()


        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))


        # Input fields
        input_frame = ttk.Frame(control_frame)
        input_frame.pack(fill=tk.X, pady=(0, 10))


        ttk.Label(input_frame, text="User ID:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.entry_id = ttk.Entry(input_frame, width=10)
        self.entry_id.insert(0, "1")
        self.entry_id.grid(row=0, column=1, padx=5, pady=5, sticky="w")


        ttk.Label(input_frame, text="Name:").grid(row=0, column=2, padx=5, pady=5, sticky="e")
        self.entry_name = ttk.Entry(input_frame, width=20)
        self.entry_name.insert(0, "User 1")
        self.entry_name.grid(row=0, column=3, padx=5, pady=5, sticky="w")


        ttk.Label(input_frame, text="Samples:").grid(row=0, column=4, padx=5, pady=5, sticky="e")
        self.entry_samples = ttk.Entry(input_frame, width=10)
        self.entry_samples.insert(0, "50")
        self.entry_samples.grid(row=0, column=5, padx=5, pady=5, sticky="w")

        # Anti-spoofing threshold (ĐƠN GIẢN HÓA)
        ttk.Label(input_frame, text="Spoof Threshold:").grid(row=1, column=0, padx=5, pady=5, sticky="e")
        self.entry_freq = ttk.Entry(input_frame, width=10)
        self.entry_freq.insert(0, "0.55")  # Ngưỡng cao hơn
        self.entry_freq.grid(row=1, column=1, padx=5, pady=5, sticky="w")

        # Checkbox enable/disable
        self.var_enable_as = tk.BooleanVar(value=True)
        self.check_antispoofing = ttk.Checkbutton(input_frame, text="Enable Anti-Spoofing", 
                                                   variable=self.var_enable_as)
        self.check_antispoofing.grid(row=1, column=2, columnspan=2, padx=5, pady=5, sticky="w")

        # Debug mode
        self.var_debug = tk.BooleanVar(value=False)
        self.check_debug = ttk.Checkbutton(input_frame, text="Debug Mode (in terminal)", 
                                           variable=self.var_debug)
        self.check_debug.grid(row=1, column=4, columnspan=2, padx=5, pady=5, sticky="w")


        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)


        self.btn_capture = ttk.Button(button_frame, text="Capture", command=self.start_capture)
        self.btn_capture.pack(side=tk.LEFT, padx=5, pady=5, ipadx=10, ipady=5)


        self.btn_train = ttk.Button(button_frame, text="Train", command=self.train_model)
        self.btn_train.pack(side=tk.LEFT, padx=5, pady=5, ipadx=10, ipady=5)


        self.btn_recognize = ttk.Button(button_frame, text="Recognize", command=self.start_recognize)
        self.btn_recognize.pack(side=tk.LEFT, padx=5, pady=5, ipadx=10, ipady=5)


        self.btn_stop = ttk.Button(button_frame, text="Stop", command=self.stop_mode)
        self.btn_stop.pack(side=tk.LEFT, padx=5, pady=5, ipadx=10, ipady=5)


        # Status
        status_frame = ttk.LabelFrame(main_frame, text="Status", padding="5")
        status_frame.pack(fill=tk.X)


        self.status = tk.StringVar(value="Ready - Threshold: 0.55 (Higher = Less False Positive)")
        status_label = ttk.Label(status_frame, textvariable=self.status, font=("Arial", 9))
        status_label.pack()


    def start_capture(self):
        try:
            self.user_id = int(self.entry_id.get())
            self.max_samples = int(self.entry_samples.get())
        except ValueError:
            messagebox.showerror("Error", "User ID và Samples phải là số")
            return
        
        name = self.entry_name.get().strip()
        if name:
            self.names[self.user_id] = name
        
        self.sample_count = 0
        self.mode = "capture"
        save_dir = os.path.join(DATA_DIR, str(self.user_id))
        os.makedirs(save_dir, exist_ok=True)
        self.status.set(f"Capturing for User {self.user_id} - {name}")


    def train_model(self):
        faces = []
        labels = []


        if not os.path.isdir(DATA_DIR):
            messagebox.showerror("Error", "Chưa có thư mục data/")
            return


        for label_name in os.listdir(DATA_DIR):
            label_path = os.path.join(DATA_DIR, label_name)
            if not os.path.isdir(label_path):
                continue
            try:
                label = int(label_name)
            except ValueError:
                continue


            for filename in os.listdir(label_path):
                img_path = os.path.join(label_path, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                faces.append(img)
                labels.append(label)


        if len(faces) == 0:
            messagebox.showerror("Error", "Không có dữ liệu để train")
            return


        faces_np = np.array(faces)
        labels_np = np.array(labels)


        self.status.set(f"Training với {len(faces)} ảnh...")
        self.root.update()


        recognizer.train(faces_np, labels_np)
        recognizer.save(MODEL_PATH)
        
        messagebox.showinfo("Success", f"Train xong!\nĐã lưu {MODEL_PATH}")
        self.status.set("Training completed")


    def start_recognize(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", "Chưa có model.yml, hãy Train trước")
            return
        
        try:
            self.freq_threshold = float(self.entry_freq.get())
        except ValueError:
            messagebox.showerror("Error", "Spoof Threshold phải là số (ví dụ: 0.55)")
            return
        
        self.enable_antispoofing = self.var_enable_as.get()
        self.debug_mode = self.var_debug.get()
        
        recognizer.read(MODEL_PATH)
        self.tracker = CentroidTracker()
        self.mode = "recognize"
        
        if self.enable_antispoofing:
            self.status.set(f"Anti-Spoofing ON (thresh={self.freq_threshold:.2f}) - Higher = Stricter")
        else:
            self.status.set("Recognizing (Anti-Spoofing OFF)")


    def stop_mode(self):
        self.mode = None
        self.tracker = CentroidTracker()
        self.status.set("Stopped")


    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (640, 480))
            
            all_boxes = detect_faces_mediapipe(frame, self.detector)


            if self.mode == "capture":
                save_dir = os.path.join(DATA_DIR, str(self.user_id))
                for (x, y, w, h) in all_boxes:
                    roi_color = frame[y:y+h, x:x+w]
                    if roi_color.size == 0:
                        continue
                    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
                    roi = cv2.resize(gray, (200, 200))
                    
                    self.sample_count += 1
                    cv2.imwrite(os.path.join(save_dir, f"{self.user_id}_{self.sample_count}.jpg"), roi)
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                    cv2.putText(frame, f"Saved: {self.sample_count}/{self.max_samples}", 
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    if self.sample_count >= self.max_samples:
                        self.mode = None
                        self.status.set(f"Captured {self.sample_count} images")
                        break


            elif self.mode == "recognize":
                valid_boxes = []
                valid_labels = []
                unknown_boxes = []
                spoof_count = 0


                for (x, y, w, h) in all_boxes:
                    roi_color = frame[y:y+h, x:x+w]
                    if roi_color.size == 0:
                        unknown_boxes.append((x, y, w, h))
                        continue
                    
                    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
                    roi = cv2.resize(gray, (200, 200))
                    
                    # ===== ANTI-SPOOFING ĐƠN GIẢN =====
                    if self.enable_antispoofing:
                        is_spoof, high_ratio = detect_spoof_simple(
                            roi, 
                            freq_thresh=self.freq_threshold,
                            debug=self.debug_mode
                        )
                        
                        if is_spoof:
                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                            cv2.putText(frame, f"SPOOF! ({high_ratio:.2f})", (x, y-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            spoof_count += 1
                            continue
                        else:
                            # Hiển thị tỉ lệ để debug
                            cv2.putText(frame, f"OK: {high_ratio:.2f}", (x, y+h+20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    # ==================================
                    
                    # Nhận diện
                    label, confidence = recognizer.predict(roi)
                    
                    if confidence < self.conf_threshold:
                        name = self.names.get(label, f"ID{label}")
                        valid_boxes.append((x, y, w, h))
                        valid_labels.append((name, confidence))
                    else:
                        unknown_boxes.append((x, y, w, h))


                # Cập nhật tracker
                objects, labels_dict = self.tracker.update(valid_boxes, valid_labels)


                # Vẽ kết quả
                for objectID, centroid in objects.items():
                    text_label, conf = labels_dict[objectID]
                    
                    min_dist = float('inf')
                    closest_box = None
                    for (x, y, w, h) in valid_boxes:
                        cX = int(x + w / 2.0)
                        cY = int(y + h / 2.0)
                        d = np.sqrt((cX - centroid[0])**2 + (cY - centroid[1])**2)
                        if d < min_dist:
                            min_dist = d
                            closest_box = (x, y, w, h)


                    if closest_box and min_dist < 100:
                        x, y, w, h = closest_box
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
                        cv2.putText(frame, f"ID:{objectID} {text_label}", (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


                for (x, y, w, h) in unknown_boxes:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                    cv2.putText(frame, "UNKNOWN", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


                # Thống kê
                if self.enable_antispoofing:
                    cv2.putText(frame, f"Real: {len(objects)} | Unknown: {len(unknown_boxes)} | Spoof: {spoof_count}", 
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                else:
                    cv2.putText(frame, f"Tracked: {len(objects)} | Unknown: {len(unknown_boxes)}", 
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)


        self.root.after(15, self.update_frame)


    def on_close(self):
        self.cap.release()
        self.detector.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceApp(root)
    root.mainloop()
