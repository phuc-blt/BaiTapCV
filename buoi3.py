import cv2
import numpy as np
im = cv2.imread('10.jpg')
ims = cv2.imread('9.jpg')
kernel = np.ones((7,7), np.uint8)
'''
for i in range(0,3):
    dilated = cv2.dilate(im, kernel, iterations=i+1)
    cv2.imshow('Dilated {} times'.format(i+1), dilated)
    cv2.waitKey(0)
'''
'''
opened = cv2.morphologyEx(im, cv2.MORPH_OPEN, kernel)
cv2.imshow('Opened', opened)
cv2.waitKey(0)
'''
(B, G, R) = cv2.split(im)

closed = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kernel)
cv2.imshow('Closed', closed)
cv2.waitKey(0)