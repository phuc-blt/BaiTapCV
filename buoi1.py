import cv2
import numpy as np
#imread : cv2.imread
#imwrite : cv2.imwrite
#imshow : cv2.imshow
#imdecode : cv2.imdecode
#resize : cv2.resize
old_img = cv2.imread('/home/phuc/Downloads/download.jpeg')
#cv2.imshow('Old Image', old_img)
#cv2.waitKey(0)
#new_img = cv2.imwrite('/home/phuc/Downloads/download_copy.jpeg', old_img)
#(h, w) = old_img.shape[:2]
#print(h)
#print(w)
#(b,g,r) = old_img[0,0]
#print("Red: {}, Green: {}, Blue: {}".format(r,g,b))
#h = int(w+h/2)
#w = int(h+w/2)
#new_img = cv2.resize(old_img, (w,h))
#cv2.imshow('New Image', new_img)
#cv2.waitKey(0)
#(h,w) = old_img.shape[:2]
#old_img[0:h//2, w//2:w] = 0
#cv2.imshow('New Image', old_img)
#cv2.waitKey(0)
#cv2.line #ve duong thang
#cv2.rectangle #ve hinh chu nhat
#cv2.circle #ve hinh tron
#np.zeros #tao ma tran toan so 0
#np.ones #tao ma tran toan so 1
#np.full #tao ma tran toan so k
#cv2.line(old_img, (0,0), (150,150), (255,0,0), 15) #ve duong thang (img, diem dau, diem cuoi, mau BGR, do day  )
#cv2.rectangle(old_img, (15,25), (200,150), (0,255,0), 5) #ve hinh chu nhat (img, diem tren ben trai, diem duoi ben phai, mau BGR, do day)
#cv2.circle(old_img, (400,50), 30, (0,0,255), -1) #ve hinh tron (img, tam, ban kinh, mau BGR, do day(-1 la toan bo))
#old_img = np.zeros((512,512,3), np.uint8) #tao ma tran 512x512x3 toan so 0 (den)
#white = (255,255,255)
#blue = (255,0,0)
#green = (0,255,0)
#red = (0,0,255)
#cv2.line(old_img, (0,0), (511,511), white, 5) #ve duong thang (img, diem dau, diem cuoi, mau BGR, do day  )
#cv2.rectangle(old_img, (130,132), (228,226), green, -1) #ve hinh chu nhat (img, diem tren ben trai, diem duoi ben phai, mau BGR, do day)
#cv2.circle(old_img, (328,326), 63, red, 5) #ve hinh tron (img, tam, ban kinh, mau BGR, do day(-1 la toan bo))
#cv2.imshow('New Image', old_img)
#cv2.waitKey(0)      
#cv2.translate #dich chuyen
#cv2.rotate #quay
#cv2.warpAffine #bien doi anh
#cv2.getRotationMatrix2D #lay ma tran quay
#cv2.getAffineTransform #lay ma tran bien doi
#cv2.resize #thay doi kich thuoc
#cv2.flip #lat anh
#cv2.crop #cat anh
#cv2.masking #tao mat na
#cv2.add #cong hai anh
#M = np.float32([[1,0,100],[0,1,100]])
#translated = cv2.warpAffine(old_img, M, (old_img.shape[1], old_img.shape[0])) #dich chuyen anh (img, ma tran dich chuyen, kich thuoc anh)
#cv2.imshow('Translated', translated)
#cv2.waitKey(0)
#M = cv2.getRotationMatrix2D((old_img.shape[1]//2, old_img.shape[0]//2), 45, 1) #lay ma tran quay (tam quay, goc quay, ti le)
#rotated = cv2.warpAffine(old_img, M, (old_img.shape[1], old_img.shape[0])) #quay anh (img, ma tran quay, kich thuoc anh)
#cv2.imshow('Rotated', rotated)
#cv2.waitKey(0)
cv2.imshow('Old Image', old_img)
new_width = 400
ratio = new_width / old_img.shape[1]
dim = (new_width, int(old_img.shape[0] * ratio))
resized = cv2.resize(old_img, dim, interpolation=cv2.INTER_AREA) 
cv2.imshow('Resized', resized)
cv2.waitKey(0)