import cv2
import numpy as np
from matplotlib import pyplot as plt


img = cv2.imread('image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Tạo mask cho màu đỏ
mask_red1 = cv2.inRange(img_hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(img_hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)


# Làm sạch nhiễu
kernel = np.ones((5,5), np.uint8)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

# Tìm contours
contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_red = img_rgb.copy()


for cnt in contours_red:
    area = cv2.contourArea(cnt)
    if area > 500:  # Lọc nhiễu nhỏ
        
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_red, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img_red, 'Red', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)



# ==== PHẦN 2: NHẬN DIỆN CÀ CHUA VÀNG ====

# Định nghĩa ngưỡng màu vàng trong HSV
lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([40, 255, 255])

# Tạo mask cho màu vàng
mask_yellow = cv2.inRange(img_hsv, lower_yellow, upper_yellow)

# Làm sạch nhiễu
mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_CLOSE, kernel)
mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_OPEN, kernel)

# Tìm contours
contours_yellow, _ = cv2.findContours(mask_yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_yellow = img_rgb.copy()


for cnt in contours_yellow:
    area = cv2.contourArea(cnt)
    if area > 500:
        
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_yellow, (x, y), (x+w, y+h), (255, 255, 0), 2)
        cv2.putText(img_yellow, 'Yellow', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)





# Định nghĩa ngưỡng màu xanh trong HSV
lower_green = np.array([40, 40, 40])
upper_green = np.array([80, 255, 255])

# Tạo mask cho màu xanh
mask_green = cv2.inRange(img_hsv, lower_green, upper_green)

# Làm sạch nhiễu
mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)

# Tìm contours
contours_green, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_green = img_rgb.copy()


for cnt in contours_green:
    area = cv2.contourArea(cnt)
    if area > 500:
        
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_green, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_green, 'Green', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)





"""# Kết hợp tất cả các mask
mask_all = cv2.bitwise_or(mask_red, mask_yellow)
mask_all = cv2.bitwise_or(mask_all, mask_green)

# Tìm contours tổng hợp
contours_all, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
img_all = img_rgb.copy()

for cnt in contours_all:
    area = cv2.contourArea(cnt)
    if area > 500:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Xác định màu của vùng
        roi_hsv = img_hsv[y:y+h, x:x+w]
        mean_hue = np.mean(roi_hsv[:,:,0])
        
        if (mean_hue < 10 or mean_hue > 160):
            color = (255, 0, 0)
            label = 'Red'
        elif 20 <= mean_hue <= 40:
            color = (255, 255, 0)
            label = 'Yellow'
        else:
            color = (0, 255, 0)
            label = 'Green'
        
        cv2.rectangle(img_all, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img_all, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
"""



# ==== HIỂN THỊ KẾT QUẢ ====
plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
plt.imshow(img_rgb)
plt.title('Ảnh gốc')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(img_red)

plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(img_yellow)

plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(img_green)

plt.axis('off')


plt.tight_layout()
plt.show()

