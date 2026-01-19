import cv2
import numpy as np
import matplotlib.pyplot as plt

im = cv2.imread('/home/phuc/fist/img_train/image copy.png')
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
T, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
print("Threshold value (Otsu):", T)

# Canny Edge Detection với ngưỡng tự động
v = np.median(blur)
lower = int(max(0, 0.66 * v))
upper = int(min(255, 1.33 * v))
edges = cv2.Canny(blur, lower, upper)

# Sobel Gradient
grad_x = cv2.Sobel(edges, cv2.CV_64F, 1, 0, ksize=3)
grad_y = cv2.Sobel(edges, cv2.CV_64F, 0, 1, ksize=3)
grad_x = cv2.convertScaleAbs(grad_x)
grad_y = cv2.convertScaleAbs(grad_y)

sobel = cv2.addWeighted(grad_x, 0.5, grad_y, 0.5, 0)
plt.figure(figsize=(12, 12))

plt.subplot(3, 2, 1)
plt.title("Gray Image")
plt.imshow(gray, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 2)
plt.title("Sobel X")
plt.imshow(grad_x, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 3)
plt.title("Sobel Y")
plt.imshow(grad_y, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 4)
plt.title("Sobel Combined")
plt.imshow(sobel, cmap='gray')
plt.axis('off')

plt.subplot(3, 2, 5)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(3, 2, 6)
plt.title("Canny")
plt.imshow(edges, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
cv2.waitKey(0)