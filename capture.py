import cv2
import os
import time
from collections import deque

# RTSP URL
rtsp_url = 'rtsp://'



# Folder setup
main_folder = 'Videos'
sub_folder = 'Frames'
save_path = os.path.join(main_folder, sub_folder)
os.makedirs(save_path, exist_ok=True)

# Initialize a deque to store the last 20 frames
frame_queue = deque(maxlen=200)
save_counter = 1  # Counter to cycle through filenames 01 to 20

# Open the RTSP stream
cap = cv2.VideoCapture(rtsp_url)

if not cap.isOpened():
    print("Failed to connect to the RTSP stream.")
else:
    print("Connected to the RTSP stream. Capturing the latest 20 frames continuously, overwriting frame_01 to frame_20 (press Ctrl+C to stop).")
    while True:
        ret, frame = cap.read()
        if ret:
            frame_queue.append(frame)  # Add the new frame to the queue

            if len(frame_queue) == 200:
                # Save the oldest frame (now at the left of the full queue)
                oldest_frame = frame_queue[0]
                filename = os.path.join(save_path, f'frame_{save_counter:02d}.jpg')
                cv2.imwrite(filename, oldest_frame)
                print(f'Saved current frame as: {filename}')

                save_counter = (save_counter % 200) + 1  # Cycle counter 1 to 20

            elif len(frame_queue) < 200:
                # Save frames as they come in initially
                filename = os.path.join(save_path, f'frame_{len(frame_queue):02d}.jpg')
                cv2.imwrite(filename, frame)
                print(f'Saved initial frame: {filename}')

            # Optional: Add a small delay
            # time.sleep(0.1)
        else:
            print("Failed to capture frame, retrying...")
            time.sleep(1)

    cap.release()
    print("Finished capturing frames.")