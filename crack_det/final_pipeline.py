import cv2
import numpy as np
from ultralytics import YOLO
from skimage.filters import frangi
# Load model and video
model = YOLO(r"yolov8-seg-custom.pt")


# Thresholds
small_threshold = 0.10
high_threshold  = 0.50
crack_threshold = 0.0035

def detect_cracks_advanced(coconut_img):
    gray = cv2.cvtColor(coconut_img, cv2.COLOR_BGR2GRAY)

    #denoised = cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=5, searchWindowSize=15)
    bilateral = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    blurred = cv2.GaussianBlur(bilateral, (3,3), sigmaX=0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6,6))
    enhanced = clahe.apply(blurred)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)

    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    mask = np.zeros_like(cleaned)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = max(w, h) / (min(w, h) + 1e-5)
        if area > 75 and aspect_ratio > 5:
            mask[labels == i] = 255

    return mask

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h_img, w_img = frame.shape[:2]

    results = model(frame, verbose=False, retina_masks=True)
    r = results[0]

    if r.masks is not None and len(r.masks) > 0:
        for i in range(len(r.masks)):
            poly = r.masks.xy[i]
            if poly is None or len(poly) < 3:
                continue

            pts = np.int32([poly])
            poly_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            cv2.fillPoly(poly_mask, pts, 255)

            coconut_only = cv2.bitwise_and(frame, frame, mask=poly_mask)
            x, y, w, h = cv2.boundingRect(pts)
            if w == 0 or h == 0:
                continue
            coconut_roi = coconut_only[y:y+h, x:x+w]
            roi_mask    = poly_mask[y:y+h, x:x+w]
            if coconut_roi.size == 0 or cv2.countNonZero(roi_mask) == 0:
                continue

            # Crack detection
            crack_result = detect_cracks_advanced(coconut_roi)
            cv2.imshow("crack det", crack_result)

            # Count crack pixels inside ROI
            crack_pixels = cv2.countNonZero(cv2.bitwise_and(crack_result, crack_result, mask=roi_mask))
            total_pixels = cv2.countNonZero(roi_mask)
            crack_ratio  = crack_pixels / float(total_pixels)
            print(crack_ratio)

            # Polygon area ratio
            poly_area_ratio = total_pixels / float(w_img * h_img)

            # Decide label
            if crack_ratio > crack_threshold:
                label = "Cracked Coconut"
                draw_color = (255, 255, 255)
            else:
                if poly_area_ratio < small_threshold:
                    label = "Small Coconut"
                    draw_color = (255, 0, 0)
                elif poly_area_ratio < high_threshold:
                    label = "Normal Coconut"
                    draw_color = (0, 255, 0)
                else:
                    label = "Large Coconut"
                    draw_color = (0, 0, 255)

            # Draw polygon and label
            cv2.polylines(frame, pts, True, draw_color, 2)
            p0x, p0y = int(poly[0][0]), int(poly[0][1])
            cv2.putText(frame, label, (p0x, max(0, p0y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, draw_color, 2, cv2.LINE_AA)

    cv2.resize(frame, (320, 320))
    cv2.imshow("Coconut Sorting", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
