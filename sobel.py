import cv2
import numpy as np
import sys
import os
from scipy import signal

def run_sobel(image_path):
    # טעינת התמונה
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return

    # א. המרה לגרייסקייל (Grayscale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    # הגדרת הקרנלים של Sobel
    # שימי לב: אלו מטריצות 3x3 קבועות
    Kx = np.array([[-1, 0, 1], 
                   [-2, 0, 2], 
                   [-1, 0, 1]], dtype=np.float32)
    
    Ky = np.array([[-1, -2, -1], 
                   [ 0,  0,  0], 
                   [ 1,  2,  1]], dtype=np.float32)

    # ב-ג. חישוב הקורלציה לכל ציר
    gx = signal.correlate2d(gray, Kx, mode='same')
    gy = signal.correlate2d(gray, Ky, mode='same')

    # ד. חישוב עוצמת הגרדיאנט (Magnitude)
    magnitude = np.sqrt(gx**2 + gy**2)

    # פונקציית עזר לנורמליזציה (הפיכת ערכים לטווח 0-255)
    def normalize(img_data):
        img_abs = np.abs(img_data)
        return cv2.normalize(img_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # עיבוד התמונות לשמירה
    img_gray = gray.astype(np.uint8)
    img_gx = normalize(gx)
    img_gy = normalize(gy)
    img_mag = normalize(magnitude)

    # יצירת שמות הקבצים ושמירה
    base_path, ext = os.path.splitext(image_path)
    cv2.imwrite(f"{base_path}_grayscale{ext}", img_gray)
    cv2.imwrite(f"{base_path}_gx{ext}", img_gx)
    cv2.imwrite(f"{base_path}_gy{ext}", img_gy)
    cv2.imwrite(f"{base_path}_magnitude{ext}", img_mag)

    print(f"Success! 4 images saved in {os.path.dirname(image_path)}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python sobel.py <image_path>")
    else:
        run_sobel(sys.argv[1])