import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import pyautogui
import speech_recognition as sr
import datetime
import threading
import time
import os

# ------------------ Configuration ------------------
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # BGR: Blue, Green, Red, Yellow
colorIndex = 0
paintWindow = np.ones((471, 636, 3), dtype=np.uint8) * 255  # White canvas
screenshot_folder = r"C:\Users\Mangesh\OneDrive\Tài liệu\Project\screenshots"

# Ensure the screenshot folder exists
if not os.path.exists(screenshot_folder):
    os.makedirs(screenshot_folder)

# ------------------ Speech Recognizer ------------------
r = sr.Recognizer()

def take_screenshot(folder_path):
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"screenshot_{timestamp}.png"
    path = os.path.join(folder_path, filename)
    pyautogui.screenshot(path)
    print(f"Screenshot saved: {path}")

def listen_for_command():
    with sr.Microphone() as source:
        print("Listening for command...")
        try:
            audio = r.listen(source, timeout=5, phrase_time_limit=5)
            command = r.recognize_google(audio)
            print("Command:", command)
            if "screenshot" in command.lower():
                take_screenshot(screenshot_folder)
            elif "stop" in command.lower():
                print("Stopping program by voice command...")
                os._exit(0)  # Force exit program
        except sr.WaitTimeoutError:
            pass
        except sr.UnknownValueError:
            pass
        except sr.RequestError as e:
            print("Speech recognition error:", e)

# ------------------ Drawing Thread ------------------
def loop1():
    global colorIndex, paintWindow

    # Queues to store points for each color
    bpoints = [deque(maxlen=1024)]
    gpoints = [deque(maxlen=1024)]
    rpoints = [deque(maxlen=1024)]
    ypoints = [deque(maxlen=1024)]
    blue_index = green_index = red_index = yellow_index = 0

    # Mediapipe hands
    mpHands = mp.solutions.hands
    hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.6)
    mpDraw = mp.solutions.drawing_utils

    # Use mobile camera at index 2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)


    if not cap.isOpened():
        print("Cannot open  camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Draw top buttons
        cv2.rectangle(frame, (40, 1), (140, 65), (0, 0, 0), 2)     # CLEAR
        cv2.rectangle(frame, (160, 1), (255, 65), (255, 0, 0), 2)   # BLUE
        cv2.rectangle(frame, (275, 1), (370, 65), (0, 255, 0), 2)   # GREEN
        cv2.rectangle(frame, (390, 1), (485, 65), (0, 0, 255), 2)   # RED
        cv2.rectangle(frame, (505, 1), (600, 65), (0, 255, 255), 2) # YELLOW

        cv2.putText(frame, "CLEAR", (49, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        cv2.putText(frame, "BLUE", (185, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        cv2.putText(frame, "GREEN", (298, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        cv2.putText(frame, "RED", (420, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        cv2.putText(frame, "YELLOW", (520, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        # Hand landmarks
        result = hands.process(framergb)

        if result.multi_hand_landmarks:
            landmarks = []
            for handslms in result.multi_hand_landmarks:
                for lm in handslms.landmark:
                    lmx = int(lm.x * 640)
                    lmy = int(lm.y * 480)
                    landmarks.append([lmx, lmy])
                mpDraw.draw_landmarks(frame, handslms, mpHands.HAND_CONNECTIONS)

            fore_finger = (landmarks[8][0], landmarks[8][1])
            thumb = (landmarks[4][0], landmarks[4][1])
            center = fore_finger

            cv2.circle(frame, center, 3, (0,255,0), -1)

            # Pinch detection to start new line
            if (abs(thumb[1] - center[1]) < 30):
                bpoints.append(deque(maxlen=512)); blue_index+=1
                gpoints.append(deque(maxlen=512)); green_index+=1
                rpoints.append(deque(maxlen=512)); red_index+=1
                ypoints.append(deque(maxlen=512)); yellow_index+=1

            # Button clicks at top
            elif center[1] <= 65:
                if 40 <= center[0] <= 140:  # CLEAR
                    bpoints = [deque(maxlen=512)]; gpoints = [deque(maxlen=512)]
                    rpoints = [deque(maxlen=512)]; ypoints = [deque(maxlen=512)]
                    blue_index = green_index = red_index = yellow_index = 0
                    paintWindow[67:,:,:] = 255
                elif 160 <= center[0] <= 255: colorIndex = 0
                elif 275 <= center[0] <= 370: colorIndex = 1
                elif 390 <= center[0] <= 485: colorIndex = 2
                elif 505 <= center[0] <= 600: colorIndex = 3
            else:
                if colorIndex == 0: bpoints[blue_index].appendleft(center)
                elif colorIndex == 1: gpoints[green_index].appendleft(center)
                elif colorIndex == 2: rpoints[red_index].appendleft(center)
                elif colorIndex == 3: ypoints[yellow_index].appendleft(center)

        # Draw lines
        points = [bpoints, gpoints, rpoints, ypoints]
        for i in range(len(points)):
            for j in range(len(points[i])):
                for k in range(1, len(points[i][j])):
                    if points[i][j][k-1] is None or points[i][j][k] is None:
                        continue
                    cv2.line(frame, points[i][j][k-1], points[i][j][k], colors[i], 2)
                    cv2.line(paintWindow, points[i][j][k-1], points[i][j][k], colors[i], 2)

        cv2.imshow("Output", frame)
        cv2.imshow("Paint", paintWindow)

        # Exit with key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------ Speech Thread ------------------
def loop2():
    while True:
        listen_for_command()
        time.sleep(1)

# ------------------ Main ------------------
if __name__ == "__main__":
    thread1 = threading.Thread(target=loop1)
    thread2 = threading.Thread(target=loop2)
    thread1.start()
    thread2.start()
    thread1.join()
    thread2.join()



#------------------------------------------------------------------------------------
# To Run File:

# 1. Activate virtual environment:-
# .\venv\Scripts\Activate.ps1

# 2. Run File:-
# python virtual_canva.py

# 3. To capture Screenshot:- 
# Say: Screenshot

# 4. To Stop:-
# Say: Stop