import cv2
import numpy as np
from tkinter import filedialog
from tkinter import *
from tkinter import ttk

#translate dichj chuyen
#resize thay doi kich thuoc
#rotate quay
#crop cat anh
#flip lat anh 

class Application_Tkinter:
    def random_translate(image):
        rows, cols, ch = image.shape
        scale = 10
        
        tx = np.random.randint(-cols // scale, cols // scale)
        ty = np.random.randint(-rows // scale, rows // scale)
        # translation matrix
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        # apply translation
        translated_image = cv2.warpAffine(image, M, (cols, rows))
        return translated_image

    def random_resize(image):
        rows, cols, ch = image.shape
        # random scaling factor
        scale = np.random.uniform(0.8, 0.9)
        # new dimensions
        new_cols = int(cols * scale)
        new_rows = int(rows * scale)
        # resize image
        resized_image = cv2.resize(image, (new_cols, new_rows))
        return resized_image

    def random_rotate(image):
        rows, cols, ch = image.shape
        # random rotation angle
        angle = np.random.randint(-15, 15)
        # rotation matrix
        M = cv2.getRotationMatrix2D((cols // 2, rows // 2), angle, 1)
        # apply rotation
        rotated_image = cv2.warpAffine(image, M, (cols, rows))
        return rotated_image

    def random_crop(image):
        rows, cols, ch = image.shape
        # dich chuyen ngau nhien
        crop_x = np.random.randint(0, cols // 10)
        crop_y = np.random.randint(0, rows // 10)
        # cat anh
        cropped_image = image[crop_y:rows - crop_y, crop_x:cols - crop_x]
        return cropped_image

    def random_flip(image):
        # ngau nhien chon flip code
        flip_code = np.random.randint(-1, 2)
        # apply flip
        flipped_image = cv2.flip(image, flip_code)
        return flipped_image
    
def upload_and_augment():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
    if not file_path:
        return

    im = cv2.imread(file_path)

    augmentations = [
        ("Translated", Application_Tkinter.random_translate(im)),
        ("Resized", Application_Tkinter.random_resize(im)),
        ("Rotated", Application_Tkinter.random_rotate(im)),
        ("Cropped", Application_Tkinter.random_crop(im)),
        ("Flipped", Application_Tkinter.random_flip(im))
    ]
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            window_name = param
            print(f"Clicked at ({x}, {y}) on window '{window_name}'")
    # Hiển thị ảnh gốc
    cv2.imshow('Original', im)
    cv2.setMouseCallback('Original', mouse_callback, param='Original')

    # Hiển thị các ảnh augmented với tên
    for name, aug_image in augmentations:
        cv2.imshow(name, aug_image)
        cv2.setMouseCallback(name, mouse_callback, param=name)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Tkinter window
root = Tk()
root.title("Image Augmentation")
btn_upload = Button(root, text="Upload Image and Augment", command=upload_and_augment)
btn_upload.pack(padx=20, pady=20)
root.mainloop()