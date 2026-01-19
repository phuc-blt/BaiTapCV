import cv2
import numpy as np


def apply_morphological_operations(image, kernel_size=(3, 3)):
    """
    Morphological operations nhẹ để giữ cả nét liền và đứt
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=1)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel_small, iterations=1)
    return closing


def region_of_interest(image):
    """
    ROI động dựa trên kích thước ảnh
    """
    height = image.shape[0]
    width = image.shape[1]
    
    polygons = np.array([
        [(int(width*0.05), height), 
         (int(width*0.95), height), 
         (int(width*0.58), int(height*0.58)), 
         (int(width*0.42), int(height*0.58))]
    ])
    
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def enhance_lanes_adaptive(image):
    """
    Tăng cường phát hiện làn đường với nhiều phương pháp kết hợp
    """
    # 1. Chuyển sang HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 2. Mask cho màu trắng (tăng range)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 40, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # 3. Mask cho màu vàng (tăng range)
    lower_yellow = np.array([10, 60, 80])
    upper_yellow = np.array([40, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # 4. Grayscale + threshold cho nét sáng
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, white_binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    # 5. Kết hợp tất cả các mask
    combined_mask = cv2.bitwise_or(white_mask, yellow_mask)
    combined_mask = cv2.bitwise_or(combined_mask, white_binary)
    
    return combined_mask


def detect_lane_lines_robust(image):
    """
    Phát hiện robust cho cả nét liền và đứt
    """
    # Tăng cường làn đường
    enhanced = enhance_lanes_adaptive(image)
    
    # Làm mờ nhẹ
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    # Morphological operations
    morph = apply_morphological_operations(blur)
    
    # Canny với 2 ngưỡng khác nhau
    canny_low = cv2.Canny(morph, 30, 100)
    canny_high = cv2.Canny(morph, 50, 150)
    
    # Kết hợp 2 Canny
    canny_combined = cv2.bitwise_or(canny_low, canny_high)
    
    # ROI
    roi = region_of_interest(canny_combined)
    
    # Hough Transform với nhiều tham số
    # Tham số 1: Cho nét đứt (minLineLength nhỏ)
    lines1 = cv2.HoughLinesP(
        roi, 
        rho=1, 
        theta=np.pi/180, 
        threshold=20,
        minLineLength=15,
        maxLineGap=250
    )
    
    # Tham số 2: Cho nét liền (minLineLength lớn hơn)
    lines2 = cv2.HoughLinesP(
        roi, 
        rho=1, 
        theta=np.pi/180, 
        threshold=40,
        minLineLength=40,
        maxLineGap=100
    )
    
    # Kết hợp cả 2 loại đường
    if lines1 is not None and lines2 is not None:
        lines = np.vstack((lines1, lines2))
    elif lines1 is not None:
        lines = lines1
    elif lines2 is not None:
        lines = lines2
    else:
        lines = None
    
    return lines, roi, canny_combined, enhanced


def filter_lines_by_slope(lines, min_slope=0.3, max_slope=3.0):
    """
    Lọc các đường theo slope hợp lý
    """
    if lines is None:
        return None
    
    filtered_lines = []
    for line in lines:
        for x1, y1, x2, y2 in line:
            if x1 == x2:
                continue
            slope = abs((y2 - y1) / (x2 - x1))
            if min_slope <= slope <= max_slope:
                filtered_lines.append([[x1, y1, x2, y2]])
    
    return np.array(filtered_lines) if filtered_lines else None


def average_slope_intercept(lines, image_shape):
    """
    Tính slope và intercept với filtering tốt hơn
    """
    left_lines = []
    left_weights = []
    right_lines = []
    right_weights = []
    
    if lines is None:
        return None, None
    
    # Lọc lines theo slope trước
    lines = filter_lines_by_slope(lines, min_slope=0.3, max_slope=3.0)
    
    if lines is None:
        return None, None
    
    for line in lines:
        for x1, y1, x2, y2 in line:
            if x1 == x2:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - (slope * x1)
            length = np.sqrt(((y2 - y1) ** 2) + ((x2 - x1) ** 2))
            
            # Phân loại trái/phải
            if slope < 0:
                left_lines.append((slope, intercept))
                left_weights.append(length)
            else:
                right_lines.append((slope, intercept))
                right_weights.append(length)
    
    # Tính weighted average
    left_lane = np.dot(left_weights, left_lines) / np.sum(left_weights) if len(left_weights) > 0 else None
    right_lane = np.dot(right_weights, right_lines) / np.sum(right_weights) if len(right_weights) > 0 else None
    
    return left_lane, right_lane


def pixel_points(y1, y2, line):
    """
    Chuyển slope/intercept thành pixel coordinates
    """
    if line is None:
        return None
    
    slope, intercept = line
    
    # Tránh division by zero
    if slope == 0:
        return None
    
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    y1 = int(y1)
    y2 = int(y2)
    
    return ((x1, y1), (x2, y2))


def lane_lines(image, lines):
    """
    Tạo đường làn từ các line segments
    """
    left_lane, right_lane = average_slope_intercept(lines, image.shape)
    
    y1 = image.shape[0]
    y2 = int(y1 * 0.58)
    
    left_line = pixel_points(y1, y2, left_lane)
    right_line = pixel_points(y1, y2, right_lane)
    
    return left_line, right_line


def draw_lane_lines(image, lines, color=[0, 255, 0], thickness=10):
    """
    Vẽ chỉ các đường làn (không vẽ vùng giữa)
    """
    line_image = np.zeros_like(image)
    
    # Vẽ đường làn
    for line in lines:
        if line is not None:
            cv2.line(line_image, line[0], line[1], color, thickness)
    
    # Kết hợp
    result = cv2.addWeighted(image, 1.0, line_image, 0.9, 0.0)
    
    return result


def process_frame(frame, show_intermediate=False):
    """
    Xử lý từng frame với adaptive detection
    """
    lines, roi, canny, enhanced = detect_lane_lines_robust(frame)
    
    lane_lines_result = lane_lines(frame, lines)
    
    result = draw_lane_lines(frame, lane_lines_result, color=[0, 255, 0], thickness=10)
    
    if show_intermediate:
        cv2.imshow('1. Enhanced Mask', enhanced)
        cv2.imshow('2. Canny Edge', canny)
        cv2.imshow('3. ROI', roi)
    
    return result


def process_video_file(input_path, output_path='output_adaptive.mp4', show_debug=False):
    """
    Xử lý video file
    """
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video: {input_path}")
        return
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"=== THÔNG TIN VIDEO ===")
    print(f"Kích thước: {frame_width}x{frame_height}")
    print(f"FPS: {fps}")
    print(f"Tổng frame: {total_frames}\n")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    if not out.isOpened():
        print(f"Lỗi: Không thể tạo file output")
        cap.release()
        return
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        percent = int(frame_count * 100 / total_frames)
        print(f"Đang xử lý: {frame_count}/{total_frames} ({percent}%) ", end='\r')
        
        processed_frame = process_frame(frame, show_intermediate=show_debug)
        out.write(processed_frame)
        
        if show_debug:
            cv2.imshow('Lane Detection', processed_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    print(f"\n✓ HOÀN TẤT! File output: {output_path}")
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Thay đổi đường dẫn của bạn ở đây
    input_path = '/home/phuc/Downloads/video-file-for-lane-detection-project/test_video.mp4'
    output_path = '/home/phuc/fist/output_adaptive.mp4'
    
    print("=== LANE DETECTION - ADAPTIVE CHO CẢ NÉT LIỀN VÀ ĐỨT ===\n")
    process_video_file(input_path, output_path, show_debug=False)
