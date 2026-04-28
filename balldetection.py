import cv2

import numpy as np

import requests

import time

import threading

from collections import deque
print('hello world")')
# ─────────────────────────────────────────────

# CONFIGURATION

# ─────────────────────────────────────────────

STREAM_URL = "http://10.54.61.164/stream"

SENSOR_URL = "http://10.54.61.164:82/distance"

OUTPUT_URL = "http://10.54.61.164:83/output"

LOWER_COLOR = np.array([35, 100, 100])

UPPER_COLOR = np.array([85, 255, 255])

REAL_BALL_DIAMETER = 6.5  # cm

distance_buffer = deque(maxlen=5)

sensor_distance = None

FOCAL_LENGTH = None

# ─────────────────────────────────────────────

# CALIBRATION (REQUIRED)

# ─────────────────────────────────────────────

def calibrate_focal_length(known_distance_cm, pixel_diameter):

    global FOCAL_LENGTH

    FOCAL_LENGTH = (pixel_diameter * known_distance_cm) / REAL_BALL_DIAMETER

    print(f"[CALIBRATION DONE] Focal Length = {FOCAL_LENGTH:.2f} px")

# ─────────────────────────────────────────────

# SENSOR THREAD

# ─────────────────────────────────────────────

def sensor_loop():

    global sensor_distance

    while True:

        try:

            r = requests.get(SENSOR_URL, timeout=0.2)

            if r.status_code == 200:

                sensor_distance = float(r.text.strip())

        except:

            sensor_distance = None

        time.sleep(0.1)

# ─────────────────────────────────────────────

# COMMUNICATION

# ─────────────────────────────────────────────

def send_output(data):

    try:

        requests.post(OUTPUT_URL, json=data, timeout=0.1)

    except:

        pass

# ─────────────────────────────────────────────

# MAIN PIPELINE

# ─────────────────────────────────────────────

def main():

    global sensor_distance

    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():

        print("Camera stream not accessible")

        return

    while True:

        ret, frame = cap.read()

        if not ret:

            continue

        frame = cv2.resize(frame, (640, 480))

        # ── DETECTION (HSV) ──

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)

        mask = cv2.erode(mask, None, iterations=2)

        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        calc_distance = None

        cx, cy = None, None

        if contours and FOCAL_LENGTH is not None:

            c = max(contours, key=cv2.contourArea)

            if cv2.contourArea(c) > 300:

                x, y, w, h = cv2.boundingRect(c)

                cx = x + w // 2

                cy = y + h // 2

                pixel_diameter = w

                # ── DEPTH ESTIMATION ──

                calc_distance = (REAL_BALL_DIAMETER * FOCAL_LENGTH) / pixel_diameter

                distance_buffer.append(calc_distance)

                calc_distance = np.mean(distance_buffer)

                # draw

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # ── DISPLAY VALUES ──

        if calc_distance is not None:

            cv2.putText(frame, f"Calc: {calc_distance:.1f} cm",

                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if sensor_distance is not None:

            cv2.putText(frame, f"Sensor: {sensor_distance:.1f} cm",

                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        fused = None

        if calc_distance is not None and sensor_distance is not None:

            fused = (calc_distance + sensor_distance) / 2

            cv2.putText(frame, f"Fused: {fused:.1f} cm",

                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        # ── COMMUNICATION ──

        if cx is not None and calc_distance is not None:

            payload = {

                "cx": int(cx),

                "cy": int(cy),

                "distance": float(calc_distance),

                "sensor": sensor_distance,

                "fused": fused

            }

            send_output(payload)

        cv2.imshow("Ball Detection System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):

            break

    cap.release()

    cv2.destroyAllWindows()

# ─────────────────────────────────────────────

# START SENSOR THREAD

# ─────────────────────────────────────────────

threading.Thread(target=sensor_loop, daemon=True).start()

# ─────────────────────────────────────────────

# ENTRY POINT

# ─────────────────────────────────────────────

if __name__ == "__main__":

    # 🔴 REQUIRED CALIBRATION STEP (RUN ONCE)

    calibrate_focal_length(

        known_distance_cm=50,

        pixel_diameter=120

    )

    main()