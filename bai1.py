import cv2
import numpy as np
from tkinter import Tk, filedialog, Button, Label, Frame
from PIL import Image, ImageTk

# --- Hàm chọn ảnh ---
def select_image():
    global image
    path = filedialog.askopenfilename(title="Select an image")
    if path:
        image = cv2.imread(path)
        show_image(image)

# --- Hiển thị ảnh trên Tkinter ---
def show_image(img):
    global photo, panel
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    photo = ImageTk.PhotoImage(img_pil)
    if panel is None:
        panel_widget = Label(root, image=photo)
        panel_widget.image = photo
        panel_widget.pack()
        globals()['panel'] = panel_widget
    else:
        panel.configure(image=photo)
        panel.image = photo

# --- Các thao tác ảnh ---
def rotate_image(angle):
    global image
    rows, cols = image.shape[:2]
    M = cv2.getRotationMatrix2D((cols//2, rows//2), angle, 1)
    image = cv2.warpAffine(image, M, (cols, rows))
    show_image(image)

def flip_image(flip_code):
    global image
    image = cv2.flip(image, flip_code)
    show_image(image)

def resize_image(scale):
    global image
    rows, cols = image.shape[:2]
    new_dims = (int(cols*scale), int(rows*scale))
    image = cv2.resize(image, new_dims)
    show_image(image)

def random_translate_image():
    global image
    rows, cols = image.shape[:2]
    tx = np.random.randint(-cols // 10, cols // 10)
    ty = np.random.randint(-rows // 10, rows // 10)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    image = cv2.warpAffine(image, M, (cols, rows))
    show_image(image)

def random_rotate_image():
    global image
    rows, cols = image.shape[:2]
    angle = np.random.randint(-15, 15)
    M = cv2.getRotationMatrix2D((cols//2, rows//2), angle, 1)
    image = cv2.warpAffine(image, M, (cols, rows))
    show_image(image)

def random_crop_image():
    global image
    rows, cols = image.shape[:2]
    crop_x = np.random.randint(0, cols // 10)
    crop_y = np.random.randint(0, rows // 10)
    image = image[crop_y:rows - crop_y, crop_x:cols - crop_x]
    show_image(image)

def random_flip_image():
    global image
    flip_code = np.random.randint(-1, 2)
    image = cv2.flip(image, flip_code)
    show_image(image)

def save_image():
    global image
    cv2.imwrite("processed_image.png", image)
    print("Saved as processed_image.png")

# --- Tkinter GUI ---
root = Tk()
root.title("Mini Photo Editor")

panel = None
image = None
photo = None

# Frame chứa các nút
button_frame = Frame(root)
button_frame.pack(side="bottom", pady=10)

# Các nút
Button(button_frame, text="Select Image", command=select_image).grid(row=0, column=0, padx=5, pady=5)
Button(button_frame, text="Rotate Left 90°", command=lambda: rotate_image(90)).grid(row=0, column=1, padx=5, pady=5)
Button(button_frame, text="Rotate Right 90°", command=lambda: rotate_image(-90)).grid(row=0, column=2, padx=5, pady=5)
Button(button_frame, text="Flip Horizontally", command=lambda: flip_image(1)).grid(row=1, column=0, padx=5, pady=5)
Button(button_frame, text="Flip Vertically", command=lambda: flip_image(0)).grid(row=1, column=1, padx=5, pady=5)
Button(button_frame, text="Resize 80%", command=lambda: resize_image(0.8)).grid(row=1, column=2, padx=5, pady=5)
Button(button_frame, text="Random Translate", command=random_translate_image).grid(row=2, column=0, padx=5, pady=5)
Button(button_frame, text="Random Rotate", command=random_rotate_image).grid(row=2, column=1, padx=5, pady=5)
Button(button_frame, text="Random Crop", command=random_crop_image).grid(row=2, column=2, padx=5, pady=5)
Button(button_frame, text="Random Flip", command=random_flip_image).grid(row=3, column=0, padx=5, pady=5)
Button(button_frame, text="Save Image", command=save_image).grid(row=3, column=1, padx=5, pady=5)

root.mainloop()
