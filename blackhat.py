import cv2
import numpy as np
im = cv2.imread('12.jpg')
kernel = np.ones((7,7), np.uint8)
blackhat = cv2.morphologyEx(im, cv2.MORPH_BLACKHAT, kernel)
cv2.imshow('Blackhat', blackhat)
cv2.waitKey(0)