import cv2
import numpy as np
import imutils
im = cv2.imread('/home/phuc/fist/img_train/image copy 6.png')
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
T, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
print("Threshold value (Otsu):", T)
contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
contourr = imutils.grab_contours(contours)
cv2.drawContours(im, contourr, -1, (0,255,0), 2)
for cnt in contourr:
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 0), 3)
cv2.imshow("Contours", im)
cv2.waitKey(0)