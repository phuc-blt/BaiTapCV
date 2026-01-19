import cv2
import numpy as np
im = cv2.imread('anh.jpg')
#(B, G, R) = cv2.split(im)
#cv2.imshow('Image', B)
#cv2.waitKey(0)
#cv2.imshow('Image', G)
#cv2.waitKey(0)
#cv2.imshow('Image', R)
#cv2.waitKey(0)
#merged = cv2.merge([R, G, B])
#cv2.imshow('Merged', merged)
#cv2.waitKey(0)




#(B, G, R) = cv2.split(im)
#B = cv2.add(B, 100)
#R = cv2.subtract(R, 50)
#im = cv2.merge([B, G, R])
#cv2.imshow('Image', im)
#cv2.waitKey(0)


#translate dichj chuyen
#resize thay doi kich thuoc
#rotate quay
#crop cat anh
#flip lat anh
'''
def random_translate(image):
    rows, cols, ch = image.shape
    scale = 10
    
    tx = np.random.randint(-cols // scale, cols // scale)
    ty = np.random.randint(-rows // scale, rows // scale)
    # translation matrix
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    # apply translation
    translated_image = cv2.warpAffine(image, M, (cols, rows))
    return translated_image

def random_resize(image):
    rows, cols, ch = image.shape
    # random scaling factor
    scale = np.random.uniform(0.8, 0.9)
    # new dimensions
    new_cols = int(cols * scale)
    new_rows = int(rows * scale)
    # resize image
    resized_image = cv2.resize(image, (new_cols, new_rows))
    return resized_image

def random_rotate(image):
    rows, cols, ch = image.shape
    # random rotation angle
    angle = np.random.randint(-15, 15)
    # rotation matrix
    M = cv2.getRotationMatrix2D((cols // 2, rows // 2), angle, 1)
    # apply rotation
    rotated_image = cv2.warpAffine(image, M, (cols, rows))
    return rotated_image

def random_crop(image):
    rows, cols, ch = image.shape
    # dich chuyen ngau nhien
    crop_x = np.random.randint(0, cols // 10)
    crop_y = np.random.randint(0, rows // 10)
    # cat anh
    cropped_image = image[crop_y:rows - crop_y, crop_x:cols - crop_x]
    return cropped_image

def random_flip(image):
    # ngau nhien chon flip code
    flip_code = np.random.randint(-1, 2)
    # apply flip
    flipped_image = cv2.flip(image, flip_code)
    return flipped_image

cv2.imshow('Translated', random_translate(im))
cv2.imshow('Resized', random_resize(im))
cv2.imshow('Rotated', random_rotate(im))
cv2.imshow('Cropped', random_crop(im))
cv2.imshow('Flipped', random_flip(im))
cv2.waitKey(0)
cv2.destroyAllWindows()
'''
'''
im=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

cv2.imshow('Old Image', im)
cv2.waitKey(0)
new=cv2.applyColorMap(im, cv2.COLORMAP_JET, im)
cv2.imshow('New Image', new)
cv2.waitKey(0)
'''
#new_img = cv2.imwrite('1_copy.jpeg', old_img)
for i in range(0,7):
    eroded = cv2.erode(im, None, iterations=i+1)
    cv2.imshow("Eroded {} times".format(i+1), eroded)
    cv2.waitKey(0)
