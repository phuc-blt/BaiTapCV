import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageDraw, ImageOps
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from scipy import ndimage

#================= CONFIG =================
MODEL_PATH = "/home/phuc/fist/mnist_hog_svm_model.pkl"
HOG_ORIENTATIONS = 9
HOG_PIX_PER_CELL = (4, 4)
HOG_CELL_PER_BLOCK = (2, 2)

# Load model
try:
    model = joblib.load(MODEL_PATH)
    print(f"✓ Model loaded: {MODEL_PATH}")
except:
    print(f"⚠ Model not found: {MODEL_PATH}")
    model = None


#================= MNIST-STYLE PREPROCESSING =================
def get_center_of_mass(img):
    """Tinh center of mass"""
    coords = np.column_stack(np.where(img > 0))
    if len(coords) == 0:
        return img.shape[0] // 2, img.shape[1] // 2
    
    weights = img[coords[:, 0], coords[:, 1]]
    cy = np.average(coords[:, 0], weights=weights)
    cx = np.average(coords[:, 1], weights=weights)
    
    return int(cy), int(cx)


def preprocess_digit_mnist_style(img):
    """Preprocessing chuan MNIST"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Denoise
    img = cv2.fastNlMeansDenoising(img, None, h=10)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4,4))
    img = clahe.apply(img)
    
    # Binarization
    _, binary1 = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary2 = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 11, 2)
    
    if np.sum(binary1) < np.sum(binary2):
        img = binary1
    else:
        img = binary2
    
    # Remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    
    # Crop to bounding box
    coords = cv2.findNonZero(img)
    if coords is None:
        return np.zeros((28, 28), dtype=np.float32)
    
    x, y, w, h = cv2.boundingRect(coords)
    cropped = img[y:y+h, x:x+w]
    
    # Resize keeping aspect ratio
    target_size = 20
    
    if h > w:
        new_h = target_size
        new_w = int(w * target_size / h)
    else:
        new_w = target_size
        new_h = int(h * target_size / w)
    
    new_w = min(new_w, target_size)
    new_h = min(new_h, target_size)
    
    if new_w < 1:
        new_w = 1
    if new_h < 1:
        new_h = 1
    
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Center of mass alignment
    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    cy_digit, cx_digit = get_center_of_mass(resized)
    center_canvas_y, center_canvas_x = 14, 14
    
    offset_y = center_canvas_y - cy_digit
    offset_x = center_canvas_x - cx_digit
    
    y_start = offset_y
    y_end = offset_y + new_h
    x_start = offset_x
    x_end = offset_x + new_w
    
    canvas_y_start = max(0, y_start)
    canvas_y_end = min(28, y_end)
    canvas_x_start = max(0, x_start)
    canvas_x_end = min(28, x_end)
    
    digit_y_start = max(0, -y_start)
    digit_y_end = digit_y_start + (canvas_y_end - canvas_y_start)
    digit_x_start = max(0, -x_start)
    digit_x_end = digit_x_start + (canvas_x_end - canvas_x_start)
    
    canvas[canvas_y_start:canvas_y_end, canvas_x_start:canvas_x_end] = \
        resized[digit_y_start:digit_y_end, digit_x_start:digit_x_end]
    
    # Normalize
    canvas = canvas.astype(np.float32) / 255.0
    
    return canvas


def extract_hog_single(img):
    """Trich HOG"""
    fd = hog(
        img,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIX_PER_CELL,
        cells_per_block=HOG_CELL_PER_BLOCK,
        visualize=False,
        feature_vector=True
    )
    return fd.reshape(1, -1)


def recognize_digit(img):
    """Nhan dien chu so"""
    if model is None:
        return "?"
    
    img = preprocess_digit_mnist_style(img)
    hog_feat = extract_hog_single(img)
    pred = model.predict(hog_feat)
    return str(pred[0])


#================= DIGIT DETECTION (GIONG BIEN SO XE) =================
def detect_digits_in_image(image):
    """
    Phat hien cac chu so trong anh (upload anh so)
    GIONG het ham detect bien so xe
    """
    h, w = image.shape[:2] if len(image.shape) == 2 else image.shape[:2]
    
    # Convert to gray if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, None, h=10)
    
    # Enhance
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # Binarization
    _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 15, 5)
    
    combined = cv2.bitwise_or(binary_otsu, binary_adaptive)
    
    # Morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter
    digit_regions = []
    
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        
        if area < 100 or ch < 15 or cw < 8:
            continue
        
        aspect_ratio = cw / float(ch)
        extent = area / (cw * ch)
        
        # Filter for digits
        if (area >= 100 and area < w*h*0.5 and
            0.2 < aspect_ratio < 1.5 and
            extent > 0.2 and
            15 <= ch <= h*0.9 and
            8 <= cw <= w*0.6):
            
            pad = 5
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + cw + pad)
            y2 = min(h, y + ch + pad)
            
            digit_roi = gray[y1:y2, x1:x2]
            digit_regions.append((x, y, cw, ch, digit_roi))
    
    # Sort left to right
    digit_regions.sort(key=lambda r: r[0])
    
    return digit_regions


#================= LICENSE PLATE DETECTION =================
def detect_license_plate_contours(image):
    """Phat hien bien so xe"""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, None, h=10)
    
    # Enhance
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # Binarization
    _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary_adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY_INV, 15, 5)
    
    combined = cv2.bitwise_or(binary_otsu, binary_adaptive)
    
    # Morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter
    digit_regions = []
    
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        
        if area < 150 or ch < 20 or cw < 10:
            continue
        
        aspect_ratio = cw / float(ch)
        extent = area / (cw * ch)
        
        if (area >= 150 and area < w*h*0.3 and
            0.2 < aspect_ratio < 3.5 and
            extent > 0.25 and
            20 <= ch <= h*0.8 and
            10 <= cw <= w*0.4):
            
            pad = 5
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + cw + pad)
            y2 = min(h, y + ch + pad)
            
            digit_roi = gray[y1:y2, x1:x2]
            digit_regions.append((x, y, cw, ch, digit_roi))
    
    # Sort
    if len(digit_regions) > 0:
        heights = [r[3] for r in digit_regions]
        median_h = np.median(heights) if len(heights) > 0 else 20
        digit_regions.sort(key=lambda r: (r[1] // int(median_h * 1.3), r[0]))
    
    return digit_regions


#================= GUI CLASS =================
class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Nhan dien chu so - Auto Detect")
        self.root.geometry("1400x750")
        self.root.configure(bg="#1e1e1e")
        
        self.canvas_img = None
        self.draw_img = None
        self.current_image = None
        self.last_x, self.last_y = None, None
        self.current_mode = None
        
        self.create_widgets()
    
    def create_widgets(self):
        # LEFT PANEL
        left_panel = tk.Frame(self.root, bg="#2d2d2d", relief=tk.FLAT)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        title_label = tk.Label(left_panel, text="CANVAS", font=("Segoe UI", 14, "bold"),
                               bg="#2d2d2d", fg="#ffffff")
        title_label.pack(pady=(10, 15))
        
        canvas_frame = tk.Frame(left_panel, bg="#000000", relief=tk.SOLID, bd=2)
        canvas_frame.pack(pady=10)
        
        self.canvas = tk.Canvas(canvas_frame, width=600, height=500, bg="#000000",
                               cursor="cross", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        
        clear_btn = tk.Button(left_panel, text="XOA CANVAS", font=("Segoe UI", 11, "bold"),
                             bg="#e74c3c", fg="white", activebackground="#c0392b",
                             relief=tk.FLAT, padx=20, pady=10, cursor="hand2",
                             command=self.clear_canvas)
        clear_btn.pack(pady=15)
        
        # RIGHT PANEL
        right_panel = tk.Frame(self.root, bg="#252525", relief=tk.FLAT)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=15, pady=15)
        
        controls_frame = tk.Frame(right_panel, bg="#252525")
        controls_frame.pack(fill=tk.X, pady=(10, 20))
        
        tk.Label(controls_frame, text="CHON CHUC NANG", font=("Segoe UI", 13, "bold"),
                bg="#252525", fg="#ffffff").pack(pady=(0, 15))
        
        btn_config = {"font": ("Segoe UI", 10, "bold"), "fg": "white", "relief": tk.FLAT,
                     "cursor": "hand2", "width": 35, "height": 2}
        
        # Mode 1: Ve tay
        mode1_frame = tk.Frame(controls_frame, bg="#252525")
        mode1_frame.pack(pady=8, fill=tk.X)
        
        self.btn_draw = tk.Button(mode1_frame, text="1. VE TAY", bg="#3498db",
                                 activebackground="#2980b9", command=self.mode_drawing,
                                 **btn_config)
        self.btn_draw.pack(side=tk.LEFT, padx=5)
        
        self.btn_recognize_draw = tk.Button(mode1_frame, text="NHAN DIEN", bg="#27ae60",
                                           activebackground="#229954",
                                           command=self.recognize_from_canvas,
                                           state=tk.DISABLED, width=12,
                                           **{k:v for k,v in btn_config.items() if k != 'width'})
        self.btn_recognize_draw.pack(side=tk.LEFT, padx=5)
        
        # Mode 2: Upload anh so (AUTO DETECT)
        mode2_frame = tk.Frame(controls_frame, bg="#252525")
        mode2_frame.pack(pady=8, fill=tk.X)
        
        self.btn_upload_digit = tk.Button(mode2_frame, text="2. UPLOAD ANH SO (Auto)",
                                         bg="#9b59b6", activebackground="#8e44ad",
                                         command=self.mode_upload_digit, **btn_config)
        self.btn_upload_digit.pack(side=tk.LEFT, padx=5)
        
        self.btn_recognize_digit = tk.Button(mode2_frame, text="NHAN DIEN", bg="#27ae60",
                                            activebackground="#229954",
                                            command=self.recognize_uploaded_digit,
                                            state=tk.DISABLED, width=12,
                                            **{k:v for k,v in btn_config.items() if k != 'width'})
        self.btn_recognize_digit.pack(side=tk.LEFT, padx=5)
        
        # Mode 3: Bien so xe
        mode3_frame = tk.Frame(controls_frame, bg="#252525")
        mode3_frame.pack(pady=8, fill=tk.X)
        
        self.btn_upload_plate = tk.Button(mode3_frame, text="3. UPLOAD BIEN SO XE",
                                         bg="#e67e22", activebackground="#d35400",
                                         command=self.mode_upload_plate, **btn_config)
        self.btn_upload_plate.pack(side=tk.LEFT, padx=5)
        
        self.btn_recognize_plate = tk.Button(mode3_frame, text="NHAN DIEN", bg="#27ae60",
                                            activebackground="#229954",
                                            command=self.recognize_license_plate,
                                            state=tk.DISABLED, width=12,
                                            **{k:v for k,v in btn_config.items() if k != 'width'})
        self.btn_recognize_plate.pack(side=tk.LEFT, padx=5)
        
        # Results
        results_frame = tk.Frame(right_panel, bg="#2d2d2d", relief=tk.SOLID, bd=1)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        tk.Label(results_frame, text="KET QUA", font=("Segoe UI", 13, "bold"),
                bg="#2d2d2d", fg="#ffffff").pack(pady=(10, 5))
        
        text_frame = tk.Frame(results_frame, bg="#2d2d2d")
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.result_text = tk.Text(text_frame, font=("Consolas", 11), bg="#1e1e1e",
                                   fg="#00ff00", insertbackground="white", relief=tk.FLAT,
                                   wrap=tk.WORD, yscrollcommand=scrollbar.set)
        self.result_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.result_text.yview)
        
        self.show_welcome_message()
    
    def show_welcome_message(self):
        self.result_text.delete(1.0, tk.END)
        welcome = """
╔════════════════════════════════════════╗
║   NHAN DIEN CHU SO - AUTO DETECT      ║
╚════════════════════════════════════════╝

[1] VE TAY - 1 chu so

[2] UPLOAD ANH SO - Tu dong phat hien
    va danh label tung so!

[3] BIEN SO XE - Tu dong phat hien
    va danh label tung ky tu!
"""
        self.result_text.insert(tk.END, welcome)
    
    #================= MODE 1: VE TAY =================
    def mode_drawing(self):
        self.current_mode = "draw"
        self.clear_canvas()
        self.canvas.config(bg="#000000")
        self.draw_img = Image.new("L", (600, 500), color=0)
        self.canvas_draw = ImageDraw.Draw(self.draw_img)
        
        self.btn_recognize_draw.config(state=tk.NORMAL)
        self.btn_recognize_digit.config(state=tk.DISABLED)
        self.btn_recognize_plate.config(state=tk.DISABLED)
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ VE TAY ═══\n\n", "header")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
    
    def start_draw(self, event):
        if self.draw_img is not None:
            self.last_x, self.last_y = event.x, event.y
    
    def draw(self, event):
        if self.draw_img is not None and self.last_x and self.last_y:
            x, y = event.x, event.y
            self.canvas.create_line(self.last_x, self.last_y, x, y, fill="white",
                                   width=20, capstyle=tk.ROUND, smooth=True)
            self.canvas_draw.line([self.last_x, self.last_y, x, y], fill=255, width=20)
            self.last_x, self.last_y = x, y
    
    def recognize_from_canvas(self):
        if self.draw_img is None:
            return
        
        img_array = np.array(self.draw_img)
        if np.sum(img_array) < 100:
            messagebox.showwarning("Canh bao", "Canvas trong!")
            return
        
        digit = recognize_digit(img_array)
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ VE TAY ═══\n\n", "header")
        self.result_text.insert(tk.END, f"    {digit}    \n\n", "result")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
        self.result_text.tag_config("result", foreground="#ffff00", font=("Consolas", 48, "bold"))
    
    #================= MODE 2: UPLOAD ANH SO (AUTO DETECT) =================
    def mode_upload_digit(self):
        file_path = filedialog.askopenfilename(
            title="Chon anh chu so viet tay (co the nhieu chu so)",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        
        if not file_path:
            return
        
        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Loi", "Khong the doc anh!")
            return
        
        self.current_mode = "digit"
        self.current_image = img.copy()
        
        # Display original
        if len(img.shape) == 3:
            display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            display_img = img
        self.display_image(display_img)
        
        self.btn_recognize_digit.config(state=tk.NORMAL)
        self.btn_recognize_draw.config(state=tk.DISABLED)
        self.btn_recognize_plate.config(state=tk.DISABLED)
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ UPLOAD ANH SO ═══\n\n", "header")
        self.result_text.insert(tk.END, f"File: {file_path.split('/')[-1]}\n\n")
        self.result_text.insert(tk.END, "Nhan 'NHAN DIEN' de tu dong\n")
        self.result_text.insert(tk.END, "phat hien va nhan dien tung so!\n")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
    
    def recognize_uploaded_digit(self):
        if self.current_image is None:
            return
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ UPLOAD ANH SO ═══\n\n", "header")
        self.result_text.insert(tk.END, "Dang xu ly...\n")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
        self.root.update()
        
        # Auto detect digits (GIONG BIEN SO XE)
        digit_regions = detect_digits_in_image(self.current_image)
        
        if len(digit_regions) == 0:
            self.result_text.insert(tk.END, "\n⚠ Khong phat hien chu so nao!\n")
            return
        
        # Draw bounding box va label
        display_img = self.current_image.copy()
        results = []
        
        for x, y, w, h, digit_roi in digit_regions:
            # Draw green box
            cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Recognize
            digit = recognize_digit(digit_roi)
            results.append(digit)
            
            # Draw label
            cv2.putText(display_img, digit, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)
        
        # Display with labels
        if len(display_img.shape) == 3:
            self.display_image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
        else:
            self.display_image(display_img)
        
        # Show results
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ UPLOAD ANH SO ═══\n\n", "header")
        self.result_text.insert(tk.END, f"Phat hien: {len(digit_regions)} chu so\n\n")
        self.result_text.insert(tk.END, "CHI TIET:\n")
        self.result_text.insert(tk.END, "─" * 40 + "\n")
        
        for i, ((x,y,w,h,_), d) in enumerate(zip(digit_regions, results)):
            self.result_text.insert(tk.END, f"[{i+1}] ({x},{y}) {w}x{h} ➜ {d}\n")
        
        self.result_text.insert(tk.END, "─" * 40 + "\n\n")
        self.result_text.insert(tk.END, "KET QUA: ", "label")
        self.result_text.insert(tk.END, f"{''.join(results)}\n", "final")
        self.result_text.insert(tk.END, "═" * 40 + "\n")
        
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
        self.result_text.tag_config("label", foreground="#ffffff", font=("Consolas", 13, "bold"))
        self.result_text.tag_config("final", foreground="#ffff00", font=("Consolas", 20, "bold"))
    
    #================= MODE 3: BIEN SO XE =================
    def mode_upload_plate(self):
        file_path = filedialog.askopenfilename(
            title="Chon anh bien so xe",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")])
        
        if not file_path:
            return
        
        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Loi", "Khong the doc anh!")
            return
        
        self.current_mode = "plate"
        self.current_image = img.copy()
        self.display_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        self.btn_recognize_plate.config(state=tk.NORMAL)
        self.btn_recognize_draw.config(state=tk.DISABLED)
        self.btn_recognize_digit.config(state=tk.DISABLED)
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ BIEN SO XE ═══\n\n", "header")
        self.result_text.insert(tk.END, f"File: {file_path.split('/')[-1]}\n\n")
        self.result_text.insert(tk.END, "Nhan 'NHAN DIEN'\n")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
    
    def recognize_license_plate(self):
        if self.current_image is None:
            return
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ BIEN SO XE ═══\n\n", "header")
        self.result_text.insert(tk.END, "Dang xu ly...\n")
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
        self.root.update()
        
        # Detect contours
        digit_regions = detect_license_plate_contours(self.current_image)
        
        if len(digit_regions) == 0:
            self.result_text.insert(tk.END, "\n⚠ Khong phat hien!\n")
            return
        
        display_img = self.current_image.copy()
        results = []
        
        for x, y, w, h, digit_roi in digit_regions:
            cv2.rectangle(display_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            digit = recognize_digit(digit_roi)
            results.append(digit)
            cv2.putText(display_img, digit, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 255, 0), 2)
        
        self.display_image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB))
        
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "═══ BIEN SO XE ═══\n\n", "header")
        self.result_text.insert(tk.END, f"Phat hien: {len(digit_regions)}\n\n")
        self.result_text.insert(tk.END, "CHI TIET:\n")
        self.result_text.insert(tk.END, "─" * 40 + "\n")
        
        for i, ((x,y,w,h,_), d) in enumerate(zip(digit_regions, results)):
            self.result_text.insert(tk.END, f"[{i+1}] ({x},{y}) ➜ {d}\n")
        
        self.result_text.insert(tk.END, "─" * 40 + "\n\n")
        self.result_text.insert(tk.END, "BIEN SO: ", "label")
        self.result_text.insert(tk.END, f"{''.join(results)}\n", "final")
        self.result_text.insert(tk.END, "═" * 40 + "\n")
        
        self.result_text.tag_config("header", foreground="#00ffff", font=("Consolas", 12, "bold"))
        self.result_text.tag_config("label", foreground="#ffffff", font=("Consolas", 13, "bold"))
        self.result_text.tag_config("final", foreground="#ff6600", font=("Consolas", 18, "bold"))
    
    #================= HELPERS =================
    def display_image(self, img):
        self.canvas.delete("all")
        
        if len(img.shape) == 2:
            pil_img = Image.fromarray(img)
        else:
            pil_img = Image.fromarray(img)
        
        pil_img.thumbnail((600, 500), Image.Resampling.LANCZOS)
        self.canvas_img = ImageTk.PhotoImage(pil_img)
        self.canvas.create_image(300, 250, image=self.canvas_img)
        self.canvas.config(bg="#1e1e1e")
    
    def clear_canvas(self):
        self.canvas.delete("all")
        self.canvas.config(bg="#000000")
        self.draw_img = None
        self.canvas_img = None
        self.current_image = None
        self.last_x, self.last_y = None, None
        
        self.btn_recognize_draw.config(state=tk.DISABLED)
        self.btn_recognize_digit.config(state=tk.DISABLED)
        self.btn_recognize_plate.config(state=tk.DISABLED)
        
        if self.current_mode is None:
            self.show_welcome_message()


#================= MAIN =================
if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()
