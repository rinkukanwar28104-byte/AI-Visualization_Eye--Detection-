import cv2
import mediapipe as mp
import random
import time
import tkinter as tk
import threading
from PIL import Image, ImageTk

# -------------------- Helper Functions --------------------
def estimate_distance(eye_width):
    if eye_width == 0:
        return 0
    focal_length = 300
    real_eye_width = 6
    return int((real_eye_width * focal_length) / eye_width)

def check_blur(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur_value = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_value < 100:
        return "Blur"
    elif blur_value < 200:
        return "Slightly Blur"
    else:
        return "Clear"

def show_vision_test(frame, distance):
    if distance < 40:
        text = "Very Close - Vision OK"
    elif 40 <= distance < 60:
        text = "Normal Range"
    else:
        text = "Far - Check Visibility"

    cv2.putText(frame, text, (50,100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

# -------------------- AI FUNCTION --------------------
def start_ai():

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh()
    cap = cv2.VideoCapture(0)

    blink_count = 0
    eye_closed = False
    prev_ratio = 0

    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    letters = ['A', 'B', 'C', 'D', 'E']
    current_letter = 0
    results = []

    letter_sizes = random.sample([2, 1, 3, 1.5, 4], len(letters))
    LETTER_DISPLAY_TIME = 3
    letter_start_time = time.time()

    # -------------------- Eye Ratio --------------------
    def eye_ratio(eye_points, landmarks, w, h):
        nonlocal prev_ratio
        points = []
        for p in eye_points:
            x = int(landmarks[p].x * w)
            y = int(landmarks[p].y * h)
            points.append((x, y))

        v1 = abs(points[1][1] - points[5][1])
        v2 = abs(points[2][1] - points[4][1])
        h1 = abs(points[0][0] - points[3][0])

        if h1 == 0:
            return prev_ratio

        return (v1 + v2) / (2.0 * h1)

    # -------------------- Main Loop --------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_mesh = face_mesh.process(rgb)

        vision_status = "No Face Detected"
        distance = 0
        camera_status = check_blur(frame)

        if results_mesh.multi_face_landmarks:
            for face_landmarks in results_mesh.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                # Blink Detection
                left_ratio = eye_ratio(LEFT_EYE, landmarks, w, h)
                right_ratio = eye_ratio(RIGHT_EYE, landmarks, w, h)
                ratio = (left_ratio + right_ratio) / 2

                if ratio < 0.24 and (prev_ratio - ratio) > 0.02:
                    eye_closed = True
                elif ratio > 0.26:
                    if eye_closed:
                        blink_count += 1
                        eye_closed = False

                prev_ratio = ratio

                # Draw eye points
                for point in LEFT_EYE + RIGHT_EYE:
                    x = int(landmarks[point].x * w)
                    y = int(landmarks[point].y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                # Distance
                x1 = int(landmarks[33].x * w)
                x2 = int(landmarks[133].x * w)
                eye_width = abs(x2 - x1)
                distance = estimate_distance(eye_width)

                show_vision_test(frame, distance)

                # Vision Status
                if ratio < 0.22:
                    vision_status = "Blur"
                elif ratio < 0.26:
                    vision_status = "Slightly Blur"
                else:
                    vision_status = "Clear"

        # Alphabet Test
        if current_letter < len(letters):
            font_size = letter_sizes[current_letter]
            cv2.putText(frame, letters[current_letter], (300, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, font_size, (255, 255, 255), 5)

            if time.time() - letter_start_time > LETTER_DISPLAY_TIME:
                results.append({
                    "Letter": letters[current_letter],
                    "Distance": distance,
                    "Camera": camera_status,
                    "Vision": vision_status,
                    "Blink": blink_count
                })
                current_letter += 1
                letter_start_time = time.time()

        # UI Text
        cv2.putText(frame, f"Blink Count: {blink_count}", (50, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"Vision Status: {vision_status}", (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, f"Camera Status: {camera_status}", (50, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, f"Distance: {distance}", (50, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Eye Test System", frame)
#         img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         img = Image.fromarray(img)

#         imgtk = ImageTk.PhotoImage(image=img)

#         camera_label.imgtk = imgtk
#         camera_label.configure(image=imgtk)

#         status_label.config(
#     text=f"Blinks: {blink_count} | Distance: {distance} cm | Vision: {vision_status}"
# )

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        # if not root.winfo_exists():
        #    break

    cap.release()
    cv2.destroyAllWindows()

    # -------------------- Final Results --------------------
    print("\nFinal Results:")
    for r in results:
        print(r)

    # -------------------- Final Suggestion --------------------
    blurred_letters = [r for r in results if r["Vision"] in ["Blur", "Slightly Blur"]]

    if len(blurred_letters) > 2:
        print("\nYour vision might need a check-up ")
    elif len(blurred_letters) == 2:
        print("\nYour vision is slightly blurry. Keep an eye on it!")
    else:
        print("\nYour vision seems clear!")

# -------------------- UI --------------------
def run_ai_thread():
    threading.Thread(target=start_ai).start()
#def run_ai_thread():
    #start_ai()

root = tk.Tk()
root.title("AI Eye Test System ")
root.geometry("350x250")

label = tk.Label(root, text="AI Visual Project", font=("Arial", 16))
label.pack(pady=20)

start_btn = tk.Button(root, text="Start Detection", command=run_ai_thread)
start_btn.pack(pady=10)

exit_btn = tk.Button(root, text="Exit", command=root.quit)
exit_btn.pack(pady=10)

root.mainloop()

# root = tk.Tk()
# root.title("AI Eye Test System")
# root.geometry("1000x750")

# label = tk.Label(root,
#                  text="AI Visual Project",
#                  font=("Arial", 18, "bold"))
# label.pack(pady=10)

# camera_label = tk.Label(root)
# camera_label.pack()

# status_label = tk.Label(root,
#                         text="Waiting...",
#                         font=("Arial", 12))
# status_label.pack(pady=10)

# start_btn = tk.Button(root,
#                       text="Start Detection",
#                       command=run_ai_thread)
# start_btn.pack(pady=10)

# exit_btn = tk.Button(root,
#                      text="Exit",
#                      command=root.quit)
# exit_btn.pack(pady=10)

# root.mainloop()