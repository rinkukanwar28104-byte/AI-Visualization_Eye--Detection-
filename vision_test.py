import cv2

def show_vision_test(frame, distance):
    
    if distance < 40:
        text = "Very Close - Vision OK"
    elif 40 <= distance < 60:
        text = "Normal Range"
    else:
        text = "Far - Check Visibility"

    cv2.putText(frame, text, (50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)