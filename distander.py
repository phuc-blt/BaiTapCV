import cv2
import imutils
import numpy as np

class DistanceFinder:
    def __init__(self, knownWidth, knownDistance):
        # Lưu chiều rộng thật và khoảng cách thật của vật chuẩn (đơn vị inch hoặc cm)
        self.knownWidth = knownWidth
        self.knownDistance = knownDistance
        self.focalLength = 0

    def calibrate(self, width):
        # Hiệu chuẩn tiêu cự dựa trên vật chuẩn
        self.focalLength = (width * self.knownDistance) / self.knownWidth

    def distance(self, perceivedWidth):
        # Tính khoảng cách từ camera đến vật thể
        return (self.knownWidth * self.focalLength) / perceivedWidth

    # ------------------- auto_canny -------------------
    @staticmethod
    def auto_canny(image, sigma=0.33):
        """
        Phát hiện biên rõ và ổn định hơn bằng Canny tự động.
        Kết hợp CLAHE (tăng tương phản cục bộ), Gaussian blur và sharpen.
        """
        # Chuyển sang grayscale nếu là ảnh màu
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Cân bằng sáng cục bộ (CLAHE) để tăng tương phản
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Làm mờ nhẹ để giảm nhiễu
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

        # Tăng độ nét để làm nổi biên
        sharpen = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

        # Tính ngưỡng Canny tự động theo median
        v = np.median(sharpen)
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))

        edges = cv2.Canny(sharpen, lower, upper)

        # Đóng các khe hở nhỏ trong biên để liền mạch hơn
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        edges = cv2.dilate(edges, kernel, iterations=1)

        return edges

    # ------------------- findSquareMarker -------------------
    @staticmethod
    def findSquareMarker(image, debug=False):
        """
        Tìm contour có hình dạng gần vuông/chữ nhật trong ảnh.
        Trả về (x, y, w, h) của marker nếu tìm thấy, ngược lại trả về None.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=1.0, beta=10)

        # Gọi auto_canny để phát hiện biên
        edged = DistanceFinder.auto_canny(gray)

        # morphology để đóng khoảng trống
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)

        # Debug visualization
        if debug:
            cv2.imshow("Gray", gray)
            cv2.imshow("Edges", edged)
            cv2.imshow("Closed", closed)
            cv2.waitKey(1)

        # Tìm contour
        cnts = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)

            if len(approx) >= 4 and cv2.contourArea(c) > 300:
                (x, y, w, h) = cv2.boundingRect(approx)
                aspectRatio = w / float(h)

                if 0.2 < aspectRatio < 3.0:
                    return (x, y, w, h)

        print("[WARNING] Không tìm thấy contour phù hợp.")
        return None

    # ------------------- draw -------------------
    @staticmethod
    def draw(image, boundingBox, dist, color=(0, 255, 0), thickness=2):
        """
        Vẽ khung quanh marker và hiển thị khoảng cách (feet).
        """
        (x, y, w, h) = boundingBox
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(image, "%.2fft" % (dist / 12), (image.shape[1] - 200, image.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 3)
        return image
