# YOLO Detection Frontend - Setup & Usage Guide

## Overview
Your Flask web application now has an enhanced HTML frontend with two main features:
1. **Upload Video** - Process video files with YOLO detection
2. **Live Webcam** - Real-time detection from your webcam

## Features

### 📹 Upload Video Mode
- Drag and drop or click to upload videos (MP4, AVI, MOV, MKV)
- Shows file size and validation
- Real-time progress bar while processing
- Displays total frames and processed frames count
- Can stop processing at any time

### 🎥 Live Webcam Mode
- Click "Live Webcam" button to start streaming
- Real-time YOLO detection on webcam feed
- Shows live indicator with blinking dot
- Can stop webcam stream anytime

## How to Run

### 1. Install Dependencies
Make sure you have all requirements installed:
```bash
pip install -r requirements.txt
```

### 2. Start the Flask Server
```bash
python app.py
```

The server will start at `http://localhost:5000`

### 3. Open in Browser
Navigate to `http://localhost:5000` in your web browser

## File Structure
```
selfe hackathon/
├── app.py                    # Flask backend server
├── main.py                   # Standalone webcam script
├── yolo_inference.py         # YOLO inference utilities
├── best.pt                   # YOLO model weights
├── requirements.txt          # Python dependencies
├── templates/
│   └── index.html           # Enhanced frontend (NEW)
├── uploads/                 # Uploaded video files
└── runs/
    └── detect/
        └── predict/         # Detection outputs
```

## Backend Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serves the HTML frontend |
| `/upload` | POST | Upload and process video |
| `/video_feed` | GET | Stream processed video |
| `/video_info` | GET | Get current processing stats |
| `/stop_processing` | POST | Stop video processing |
| `/start_webcam` | POST | Start webcam stream |
| `/webcam_feed` | GET | Stream live webcam |
| `/stop_webcam` | POST | Stop webcam stream |

## Keyboard Shortcuts (Frontend)
- Click mode buttons to switch between Upload and Live modes
- Enter to upload when file is selected

## Troubleshooting

### Webcam not working?
- Check camera permissions
- Ensure no other app is using the camera
- Try restarting the application

### Video upload fails?
- Check file format (must be MP4, AVI, MOV, or MKV)
- Verify file is less than 500MB
- Ensure uploads folder has write permissions

### Slow processing?
- Reduce video resolution before uploading
- Check system CPU/GPU usage
- Lower confidence threshold in app.py (currently 0.5)

## Customization

### Change Confidence Threshold
Edit `app.py` line where it says `conf=0.5`:
```python
results = model.predict(frame, conf=0.5, verbose=False)  # Change 0.5 to desired value
```

### Change Port
Edit `app.py` last line:
```python
app.run(debug=True, port=5000)  # Change port number
```

### Adjust Upload Size Limit
Edit `app.py` line:
```python
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # Change to your desired limit
```

## Frontend Highlights
- ✨ Modern gradient design
- 📱 Responsive on mobile devices
- 🎨 Beautiful UI with smooth animations
- ⚡ Real-time progress tracking
- 🔴 Live webcam indicator
- 🎯 Drag-and-drop upload
- 📊 Frame statistics display

## Technical Stack
- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Computer Vision**: YOLO (Ultralytics)
- **Video Processing**: OpenCV
- **Streaming**: MJPEG format

Enjoy your YOLO detection application! 🚀
