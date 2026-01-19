# import the necessary packages
from distander import DistanceFinder
from imutils import paths
import imutils
import cv2
import os

# Đường dẫn và tham số cần thiết
reference_image_path = "/home/phuc/fist/image/3f.jpg"  # ảnh mẫu chuẩn
ref_width_inches = 1.99          # chiều rộng thật của vật tham chiếu (inch) — ví dụ: A4 = 11.7 inch
ref_distance_inches = 2.37      # khoảng cách thật từ camera đến vật tham chiếu (inch)
images_directory = "/home/phuc/fist/image"  # thư mục chứa ảnh cần đo khoảng cách

# Kiểm tra tồn tại file/thư mục
if not os.path.exists(reference_image_path):
    raise FileNotFoundError(f"[ERROR] Không tìm thấy file: {reference_image_path}")
if not os.path.exists(images_directory):
    raise FileNotFoundError(f"[ERROR] Không tìm thấy thư mục: {images_directory}")

# load the reference image and resize it
refImage = cv2.imread(reference_image_path)
refImage = imutils.resize(refImage, height=700)

# initialize the distance finder
df = DistanceFinder(ref_width_inches, ref_distance_inches)

# tìm marker trên ảnh tham chiếu
refMarker = df.findSquareMarker(refImage)
if refMarker is None:
    print("[WARNING] Không tìm thấy marker hợp lệ, bỏ qua khung hình này.")
    exit(0)

# hiệu chuẩn (calibrate) bằng ảnh tham chiếu
df.calibrate(refMarker[2])

# tính khoảng cách và hiển thị lên ảnh tham chiếu
distance_value = df.distance(refMarker[2])
refImage = df.draw(refImage, refMarker, distance_value)

cv2.imshow("Reference", refImage)
cv2.waitKey(1000)  # mở 1s rồi tiếp tục

# loop qua các ảnh trong thư mục
for imagePath in paths.list_images(images_directory):
    filename = os.path.basename(imagePath)
    image = cv2.imread(imagePath)
    if image is None:
        print(f"[WARNING] Không thể đọc ảnh: {filename}")
        continue

    image = imutils.resize(image, height=700)
    print(f"[INFO] Processing {filename}")

    # tìm marker trong ảnh
    marker = df.findSquareMarker(image)
    if marker is None:
        print(f"[INFO] Không tìm thấy marker cho {filename}")
        continue

    # tính khoảng cách và vẽ lên ảnh
    distance_value = df.distance(marker[2])
    image = df.draw(image, marker, distance_value)

    # hiển thị ảnh
    cv2.imshow("Image", image)
    key = cv2.waitKey(0)
    if key == 27:  # nhấn ESC để thoát sớm
        break

cv2.destroyAllWindows()
