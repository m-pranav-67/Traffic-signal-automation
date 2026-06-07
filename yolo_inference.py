from ultralytics import YOLO
import cv2
import os

# Path to your downloaded model file (same directory as this script)
local_model_path = os.path.join(os.path.dirname(__file__), 'best.pt')

# Load the custom-trained YOLO model
model_for_inference = YOLO(local_model_path)

# ---- VIDEO INPUT ----
# Use "video.mp4" for a file OR use 0 for webcam
video_path = "video.mp4"  # change to your video path
# video_path = 0  # uncomment this to use webcam

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()

# ---- PROCESS VIDEO FRAME-BY-FRAME ----
while True:
    ret, frame = cap.read()
    if not ret:
        break  # end of video

    # Run YOLO detection on the frame
    results = model_for_inference.predict(frame, conf=0.5)

    # Plot bounding boxes
    annotated_frame = results[0].plot()

    # Display the output frame
    cv2.imshow("YOLO Car Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
