import cv2
from flask import Flask, Response
from ultralytics import YOLO

app = Flask(__name__)

# Load the YOLO11 Nano model (it will download automatically the first time)
# Nano is the smallest and fastest, perfect for initial testing on CPU/Jetson
print("Loading YOLO model...")
model = YOLO('yolo11n.pt')
print("Model loaded successfully.")

def generate_frames():
    cap = cv2.VideoCapture(0)
    
    # Set to a lower resolution for streaming stability
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Failed to open camera.")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # 1. Run YOLO inference on the frame
            # We set conf=0.5 to only show detections with >50% confidence
            results = model(frame, conf=0.5, verbose=False)
            
            # 2. Draw the bounding boxes on the frame
            # results[0].plot() returns a numpy array with the boxes drawn
            annotated_frame = results[0].plot()

            # 3. Encode the annotated frame to JPEG
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            # 4. Yield the frame to the Flask server
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
    cap.release()

@app.route('/')
def index():
    return """
    <html>
        <head>
            <title>Jetson YOLO Vision</title>
            <style>
                body { background-color: #222; color: white; text-align: center; font-family: sans-serif; }
                img { border: 2px solid #00ff00; border-radius: 8px; margin-top: 20px; box-shadow: 0 4px 8px rgba(0,255,0,0.2); }
            </style>
        </head>
        <body>
            <h1>Jetson Orin Nano - Live Object Detection</h1>
            <img src="/video_feed" width="640" height="480" />
            <p>Phase 2: YOLOv11 Nano</p>
        </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("Starting Flask server on port 5000...")
    app.run(host='0.0.0.0', port=5000, threaded=True)
