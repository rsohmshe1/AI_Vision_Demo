import cv2
from flask import Flask, Response

app = Flask(__name__)

def generate_frames():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    # We can lower the resolution to ensure smooth web streaming initially
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("Failed to open camera.")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Encode frame to JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            
            frame_bytes = buffer.tobytes()
            # Yield the frame in byte format suitable for HTTP MJPEG stream
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
    cap.release()

@app.route('/')
def index():
    return """
    <html>
        <head>
            <title>Jetson Vision Stream</title>
            <style>
                body { background-color: #222; color: white; text-align: center; font-family: sans-serif; }
                img { border: 2px solid #555; border-radius: 8px; margin-top: 20px; box-shadow: 0 4px 8px rgba(0,0,0,0.5); }
            </style>
        </head>
        <body>
            <h1>Jetson Orin Nano - Live Camera Feed</h1>
            <img src="/video_feed" width="640" height="480" />
            <p>Phase 1: Basic Streaming</p>
        </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    print("Starting Flask server on port 5000...")
    app.run(host='0.0.0.0', port=5000, threaded=True)
