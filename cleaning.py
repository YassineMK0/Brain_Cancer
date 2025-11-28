import os
from PIL import Image
import cv2
import numpy as np

# Settings - adjust thresholds here
MIN_WIDTH = 100
MIN_HEIGHT = 100
SHARPNESS_THRESHOLD = 100    # Lower = blurrier
BRIGHTNESS_LOW = 30          # Too dark below this mean intensity
BRIGHTNESS_HIGH = 220        # Too bright above this mean intensity

# Folder containing subfolders with images
DATASET_DIR = 'dataset'  # Change to your dataset folder path

def is_image_file(filename):
    ext = filename.lower().split('.')[-1]
    return ext in ['jpg', 'jpeg', 'png', 'bmp', 'tiff']

def check_image_quality(image_path):
    issues = []

    # Try opening image with PIL (catch corrupted files)
    try:
        img_pil = Image.open(image_path)
        img_pil.verify()  # Verify image integrity
    except Exception:
        issues.append('corrupted/unopenable')
        return issues  # No point checking further if corrupted

    # Reopen after verify (PIL quirk)
    img_pil = Image.open(image_path)

    # Check resolution
    width, height = img_pil.size
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        issues.append(f'low_resolution ({width}x{height})')

    # Read grayscale with OpenCV for sharpness and brightness
    img_cv = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_cv is None:
        issues.append('corrupted/unopenable_cv')
        return issues

    # Sharpness (Laplacian variance)
    lap_var = cv2.Laplacian(img_cv, cv2.CV_64F).var()
    if lap_var < SHARPNESS_THRESHOLD:
        issues.append(f'blurry (sharpness={lap_var:.2f})')

    # Brightness and contrast
    mean_intensity = np.mean(img_cv)
    if mean_intensity < BRIGHTNESS_LOW:
        issues.append(f'too_dark (mean_intensity={mean_intensity:.2f})')
    elif mean_intensity > BRIGHTNESS_HIGH:
        issues.append(f'too_bright (mean_intensity={mean_intensity:.2f})')

    return issues

def main():
    DATASET_DIR = 'D:/Brain_Cancer'
    print(f"Scanning dataset in '{DATASET_DIR}' ...")

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if not is_image_file(file):
                continue

            file_path = os.path.join(root, file)
            issues = check_image_quality(file_path)
            if issues:
                relative_path = os.path.relpath(file_path, DATASET_DIR)
                print(f"[ISSUE] {relative_path}: {', '.join(issues)}")

    print("Scan complete.")

if __name__ == '__main__':
    main()
