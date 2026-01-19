import matplotlib.pyplot as plt
import cv2
import numpy as np
im = cv2.imread('9.jpg')
img = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
img_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)[1]

kernel = np.ones((7,7), np.uint8)

opened = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, kernel)

closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

tachdoituong = cv2.bitwise_and(img_binary, cv2.bitwise_not(closed))
cv2.imshow('Original', im)
cv2.imshow('Gray', img)
cv2.imshow('Binary', img_binary)
cv2.imshow('Opened', opened)
cv2.imshow('Closed', closed)    
cv2.imshow('Tach Doi Tuong', tachdoituong)
cv2.waitKey(0)
cv2.destroyAllWindows()

