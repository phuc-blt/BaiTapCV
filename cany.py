import cv2
import numpy as np
import matplotlib.pyplot as plt
im = cv2.imread('/home/phuc/fist/img_train/image copy.png')
gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
contours, _ = cv2.findContours(blur, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contourr_retriveld = cv2.RETR_EXTERNAL
cv2.listContours(blur, contourr_retriveld, cv2.CHAIN_APPROX_SIMPLE)
cv2.RETR_LIST
cv2.RETR_CCOMP
cv2.RETR_TREE
T, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
print("Threshold value (Otsu):", T) 