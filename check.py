import cv2
import numpy as np

def detect_draw_shapes(path_image):
    img = cv2.imread(path_image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 1.0)
    v = np.median(blurred)
    lower = int(max(0, (1.0 - 0.33) * v))
    upper = int(min(255, (1.0 + 0.33) * v))
    canny = cv2.Canny(blurred, lower, upper)

    contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = img.copy()
    for contour in contours:
        if cv2.contourArea(contour) < 150:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
        area = cv2.contourArea(contour)
        circularity = (4 * np.pi * area) / (peri * peri) if peri > 0 else 0
        n = len(approx)
        name = ""
        if n == 3:
            name = "Tam giac"
        elif n == 4:
            # Coi là vuông, diamond hoặc chữ nhật tùy aspect ratio/góc
            _, _, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            rect = cv2.minAreaRect(approx)
            angle = abs(rect[2])
            if 0.95 <= aspect_ratio <= 1.05 and angle < 20:
                name = "Vuông"
            elif angle > 20 and angle < 70:
                name = "Diamond"
            else:
                name = "chu nhat"
        elif n == 5:
            name = "ngu giac"
        elif n == 6:
            name = "luc giac"
        elif n == 8:
            if circularity > 0.9:
                name = "Bat giac"
            else:
                name = "tron"
        elif n == 10:
            name = "ngoi sao"
        else:
            name = f"{n} canh"
        # Tính vị trí viết nhãn
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cX = int(M["m10"]/M["m00"])
            cY = int(M["m01"]/M["m00"])
        else:
            cX = cY = 0
        cv2.drawContours(out, [approx], -1, (0,255,0), 2)
        cv2.putText(out, name, (cX-40, cY),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    cv2.imshow("Shape Detection", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Chạy hàm với ảnh vừa gửi (tải về tên "image.jpg")
detect_draw_shapes("/home/phuc/fist/image/image copy.png")

