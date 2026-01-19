import cv2
import numpy as np
im = cv2.imread('11.jpg')
kernel = np.ones((7,7), np.uint8)

split = cv2.split(im)


closed = cv2.morphologyEx(split, cv2.MORPH_CLOSE, kernel)
cv2.imshow('Closed', closed)
cv2.waitKey(0)

merged = cv2.merge([split[0], split[1], split[2]])
cv2.imshow('Merged', merged)
cv2.waitKey(0)