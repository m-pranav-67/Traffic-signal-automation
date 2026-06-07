from ultralytics import YOLO
import cv2
import os

# Path to your downloaded model file (same directory as this script)
local_model_path = os.path.join(os.path.dirname(__file__), 'best.pt')

# Load the custom-trained YOLO model
model_for_inference = YOLO(local_model_path)

# Open webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

print("Starting real-time inference. Press 'q' to quit.")

while True:
    # Read frame from webcam
    ret, frame = cap.read()
    
    if not ret:
        print("Error: Cannot read frame from webcam")
        break
    
    # Perform inference on the frame
    results = model_for_inference.predict(frame, conf=0.5, verbose=False)
    
    # Plot the results on the frame
    annotated_frame = results[0].plot()
    
    # Display the frame
    cv2.imshow('YOLO Real-time Detection', annotated_frame)
    
    # Break loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Webcam stream closed.")