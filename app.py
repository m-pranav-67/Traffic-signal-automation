from flask import Flask, render_template, request, jsonify, Response
from ultralytics import YOLO
import cv2
import os
from pathlib import Path
import threading
import queue

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Create folders if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load YOLO model
local_model_path = os.path.join(os.path.dirname(__file__), 'best.pt')
model = YOLO(local_model_path)

# Global variables for video streaming
frame_queue = queue.Queue(maxsize=30)
processing_active = False
video_info = {'total_frames': 0, 'processed_frames': 0}
webcam_active = False
webcam_queue = queue.Queue(maxsize=30)

@app.route('/')
def index():
    return render_template('index.html')

def process_video_stream(video_path):
    global processing_active, frame_queue, video_info
    
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            frame_queue.put(None)
            return
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_info['total_frames'] = total_frames
        video_info['processed_frames'] = 0
        
        frame_count = 0
        while processing_active:
            ret, frame = cap.read()
            if not ret:
                frame_queue.put(None)  # Signal end of video
                break
            
            # Run YOLO detection
            results = model.predict(frame, conf=0.5, verbose=False)
            annotated_frame = results[0].plot()
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            
            # Put frame in queue (drop if queue is full)
            try:
                frame_queue.put_nowait(frame_bytes)
            except queue.Full:
                pass
            
            frame_count += 1
            video_info['processed_frames'] = frame_count
        
        cap.release()
    
    except Exception as e:
        print(f"Error processing video: {e}")
        frame_queue.put(None)
    finally:
        processing_active = False

@app.route('/upload', methods=['POST'])
def upload_video():
    global processing_active, frame_queue, video_info
    
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith(('.mp4', '.avi', '.mov', '.mkv')):
        return jsonify({'error': 'Invalid video format'}), 400
    
    try:
        # Save uploaded file
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(input_path)
        
        # Clear queue
        while not frame_queue.empty():
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                break
        
        # Start processing in background thread
        processing_active = True
        video_info = {'total_frames': 0, 'processed_frames': 0}
        thread = threading.Thread(target=process_video_stream, args=(input_path,))
        thread.daemon = True
        thread.start()
        
        return jsonify({'success': True, 'message': 'Video processing started...'})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame_bytes = frame_queue.get()
            if frame_bytes is None:  # End of video
                break
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + 
                   frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_info')
def get_video_info():
    return jsonify(video_info)

@app.route('/stop_processing', methods=['POST'])
def stop_processing():
    global processing_active
    processing_active = False
    return jsonify({'success': True})

def process_webcam_stream():
    global webcam_active, webcam_queue
    
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return
        
        while webcam_active:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run YOLO detection
            results = model.predict(frame, conf=0.5, verbose=False)
            annotated_frame = results[0].plot()
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()
            
            # Put frame in queue (drop if queue is full)
            try:
                webcam_queue.put_nowait(frame_bytes)
            except queue.Full:
                pass
        
        cap.release()
    
    except Exception as e:
        print(f"Error processing webcam: {e}")
    finally:
        webcam_active = False

@app.route('/start_webcam', methods=['POST'])
def start_webcam():
    global webcam_active, webcam_queue
    
    # Clear queue
    while not webcam_queue.empty():
        try:
            webcam_queue.get_nowait()
        except queue.Empty:
            break
    
    webcam_active = True
    thread = threading.Thread(target=process_webcam_stream, daemon=True)
    thread.start()
    
    return jsonify({'success': True})

@app.route('/stop_webcam', methods=['POST'])
def stop_webcam():
    global webcam_active
    webcam_active = False
    return jsonify({'success': True})

@app.route('/webcam_feed')
def webcam_feed():
    def generate():
        while True:
            frame_bytes = webcam_queue.get()
            if frame_bytes is None:
                break
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' + 
                   frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
