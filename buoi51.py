import cv2
import numpy as np
import imutils
img = cv2.imread('/home/phuc/fist/img_train/image copy 5.png')
im = cv2.imread('/home/phuc/fist/img_train/image copy 5.png')
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
T, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
print("Threshold value (Otsu):", T)
contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
contourr = imutils.grab_contours(contours)
cv2.drawContours(im, contourr, -1, (0,255,0), 2)
for i, cnt in enumerate(contourr, 1):  # enumerate từ 1
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    if area > 50:  # lọc contour quá nhỏ
        # Vẽ contour
        cv2.drawContours(im, [cnt], -1, (0,255,0), 2)
        
        # Tính tâm để vẽ số thứ tự
        M = cv2.moments(cnt)
        if M['m00'] != 0:
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            # Vẽ chữ màu cyan
            cv2.putText(im, f"No.{i}", (cx-20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)
    
    # In diện tích và chu vi ra terminal
    print(f"Contour No.{i}: Area = {int(area)}, Perimeter = {int(perimeter)}")
x, y, w, h = cv2.boundingRect(cnt)
cv2.imshow("Contours", im)
cv2.waitKey(0)