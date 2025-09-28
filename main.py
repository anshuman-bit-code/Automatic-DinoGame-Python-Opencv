import cv2
import cvzone
import numpy as np
import pyautogui
from cvzone.FPS import FPS
from mss import mss

fpsReader = FPS()


def capture_screen_region_opencv_mss(x, y, width, height):
    with mss() as sct:
        monitor = {"top": y, "left": x, "width": width, "height": height}
        screenshot = sct.grab(monitor)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img


def pre_process(_imgCrop):
    gray_frame = cv2.cvtColor(_imgCrop, cv2.COLOR_BGR2GRAY)
    _, binary_frame = cv2.threshold(gray_frame, 127, 255, cv2.THRESH_BINARY_INV)
    canny_frame = cv2.Canny(binary_frame, 50, 50)
    kernel = np.ones((5, 5))
    dilated_frame = cv2.dilate(canny_frame, kernel, iterations=2)
    return dilated_frame


def find_obstacles(_imgCrop, _imgPre):
    imgContours, conFound = cvzone.findContours(_imgCrop, _imgPre, minArea=100, filter=None)
    return imgContours, conFound


def game_logic(conFound, _imgContours, crop_offset_x, jump_distance=250):
    if conFound:
        left_most_contour = sorted(conFound, key=lambda x: x["bbox"][0])

        x, y, w, h = left_most_contour[0]["bbox"]
        real_distance = x + crop_offset_x  # add crop offset

        # Draw debug line at Dino's jump threshold
        cv2.line(_imgContours, (jump_distance - crop_offset_x, 0),
                 (jump_distance - crop_offset_x, _imgContours.shape[0]), (0, 200, 0), 2)

        if real_distance < jump_distance:
            pyautogui.press("space")
            print("jump")
    return _imgContours


while True:
    # Step 1 - Capture the game screen
    imgGame = capture_screen_region_opencv_mss(450, 300, 650, 200)

    # Step 2 - Crop near Dino
    cp = (100, 140, 110)  # (y1, y2, x1)
    imgCrop = imgGame[cp[0]:cp[1], cp[2]:]

    # Step 3 - Pre Process Image
    imgPre = pre_process(imgCrop)

    # Step 4 - Find Obstacles
    imgContours, conFound = find_obstacles(imgCrop, imgPre)

    # Step 5 - Game Logic (use real distance)
    imgContours = game_logic(conFound, imgContours, cp[2], jump_distance=300)

    # Step 6 - Display Result
    imgGame[cp[0]:cp[1], cp[2]:] = imgContours

    fps, imgGame = fpsReader.update(imgGame)

    cv2.imshow("Game", imgGame)
    cv2.imshow("Cropped", imgCrop)
    cv2.waitKey(1)
