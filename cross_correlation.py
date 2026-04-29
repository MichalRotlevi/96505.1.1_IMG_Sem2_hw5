import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

def initialize_kernel():
    # סעיף א: החזרת הקרנל כ-float32
    kernel = np.array([
        [-1,  2,  1],
        [-2,  1, -3],
        [ 3,  0, -1]
    ], dtype=np.float32)
    return kernel

def get_image():
    # סעיף ב: החזרת התמונה כ-uint8
    image = np.array([
        [103, 102, 101, 100],
        [104, 103, 102, 101],
        [ 53,  52,  51,  50],
        [ 45,  53,  52,  51]
    ], dtype=np.uint8)
    return image

def cross_correlate_loop(image, kernel):
    # סעיף ג: מימוש באמצעות לולאות ו-slicing (patch)
    img_h, img_w = image.shape
    ker_h, ker_w = kernel.shape
    
    # מימדי התוצאה ללא Padding (2x2)
    out_h = img_h - ker_h + 1
    out_w = img_w - ker_w + 1
    
    result = np.zeros((out_h, out_w), dtype=np.float32)
    
    for i in range(out_h):
        for j in range(out_w):
            # יצירת חלון (patch) מתוך התמונה
            patch = image[i : i + ker_h, j : j + ker_w]
            # מכפלה בקרנל וסכימה
            result[i, j] = np.sum(patch * kernel)
            
    return result

def cross_correlate_np(image, kernel):
    # סעיף ד: שימוש ב-sliding_window_view
    # הפונקציה מייצרת את כל החלונות האפשריים בבת אחת
    windows = sliding_window_view(image, kernel.shape)
    
    # הכפלת כל החלונות בקרנל וסכימה לאורך הצירים של החלון (צירים 2 ו-3)
    # המבנה של windows הוא (2, 2, 3, 3) - שני הצירים האחרונים הם גודל החלון
    result = np.sum(windows * kernel, axis=(2, 3))
    
    return result.astype(np.float32)

def cross_correlate_scipy(image, kernel):
    # סעיף ה: שימוש ב-scipy.signal.correlate2d
    # mode='valid' מחזיר רק את האזורים שבהם הקרנל נכנס במלואו בתמונה
    result = signal.correlate2d(image, kernel, mode='valid')
    return result.astype(np.float32)

def compare_cross_correlations():
    # סעיף ו: השוואת התוצאות
    img = get_image()
    ker = initialize_kernel()
    
    res_loop = cross_correlate_loop(img, ker)
    res_np = cross_correlate_np(img, ker)
    res_scipy = cross_correlate_scipy(img, ker)
    
    # np.allclose בודקת אם כל הערכים במערכים זהים (עם סובלנות לשגיאות עיגול קטנות)
    check1 = np.allclose(res_loop, res_np)
    check2 = np.allclose(res_np, res_scipy)
    
    return check1 and check2

if __name__ == "__main__":
    img = get_image()
    ker = initialize_kernel()
    
    print("--- Results ---")
    print("Loop Result:\n", cross_correlate_loop(img, ker))
    print("NumPy Result:\n", cross_correlate_np(img, ker))
    print("SciPy Result:\n", cross_correlate_scipy(img, ker))
    
    if compare_cross_correlations():
        print("\nSUCCESS: All methods return the same result!")
    else:
        print("\nFAILURE: Results do not match.")