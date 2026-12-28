"""Only detector input is transformed. Do not alter display, depth or ROI."""
import cv2 as cv

def detector_image(bgr,mode):
    if mode=='raw':return bgr
    gray=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
    if mode=='clahe':gray=cv.createCLAHE(clipLimit=2.,tileGridSize=(6,4)).apply(gray)
    elif mode=='equal':gray=cv.equalizeHist(gray)
    else:raise ValueError(mode)
    return cv.cvtColor(gray,cv.COLOR_GRAY2BGR)
