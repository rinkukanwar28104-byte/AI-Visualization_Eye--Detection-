

import cv2

#  Distance estimation
def estimate_distance(eye_width):
    if eye_width == 0:
        return 0

    focal_length = 300   # tuned value
    real_eye_width = 6   # approx cm

    distance = (real_eye_width * focal_length) / eye_width
    return int(distance)


#  Blur detection
def check_blur(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_value < 100:
        return "Blur Vision"
    elif blur_value < 200:
        return "Slightly Blur"
    else:
        return "Clear Vision"