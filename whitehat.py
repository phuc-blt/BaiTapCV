import cv2
import numpy as np
im = cv2.imread('13.jpeg')
ims = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
kernel = np.ones((7,7), np.uint8)
blackhat = cv2.morphologyEx(ims, cv2.MORPH_BLACKHAT, kernel)
tophat = cv2.morphologyEx(ims, cv2.MORPH_TOPHAT, kernel) 
cv2.imshow('Blackhat', blackhat)
cv2.imshow('Whitehat', tophat)
cv2.waitKey(0)