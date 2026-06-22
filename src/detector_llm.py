import cv2
import time
import threading
import os
from flask import Flask, Response
from google import genai
from PIL import Image

app = Flask(__name__)

# =====================================================================
# PHASE 3: Live LLM Scene Description (Gemini)
# =====================================================================

# Shared state between threads
latest_frame = None
current_description = "Waiting for Gemini to analyze the scene..."
frame_lock = threading.Lock()

# 1. Configure the Gemini API
api_key = os.environ.get("GEMINI_API_KEY", "").strip('"').strip("'")
client = None
if not api_key:
    print("\n" + "="*50)
    print("WARNING: GEMINI_API_KEY environment variable is missing!")
    print("Please run this script like this:")
    print("export GEMINI_API_KEY='your_api_key'")
    print("python3 detector_llm.py")
    print("="*50 + "\n")
else:
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"Error initializing Gemini client: {e}")

# =====================================================================
# THREAD B: The AI Agent
# =====================================================================
def gemini_worker():
    """Background thread that wakes up every 5 seconds to query Gemini."""
    global current_description, latest_frame
    
    if client is None or not api_key:
        current_description = "Gemini API Key missing. Please restart script with key."
        return

    while True:
        # Wait 5 seconds between queries to stay within rate limits
        time.sleep(2)
        
        # Safely grab the absolute latest frame from the camera thread
        with frame_lock:
            if latest_frame is None:
                continue
            frame_to_process = latest_frame.copy()
        
        try:
            # OpenCV stores images in BGR format, but Gemini/PIL expects RGB
            rgb_frame = cv2.cvtColor(frame_to_process, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            
            # Send the image and prompt to Gemini
            prompt = "Describe what is happening in this scene in one short, concise sentence."
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[prompt, pil_img]
            )
            
            if response.text:
                # Update the shared description variable (clean up newlines)
                current_description = response.text.strip().replace('\n', ' ')
                print(f"[Gemini] {current_description}")
                
        except Exception as e:
            print(f"[Gemini Error]: {e}")
            current_description = "Error generating description. Check API limits."

# =====================================================================
# THREAD A: The Streamer
# =====================================================================
def generate_frames():
    """Main camera thread running as fast as possible."""
    global latest_frame, current_description
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Failed to open camera.")
        return

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            time.sleep(0.1)
            continue

        # Save the frame to the shared variable for the Gemini thread
        with frame_lock:
            latest_frame = frame.copy()

        # Overlay the Gemini description onto the video
        text = current_description
        
        # 1. Draw a semi-transparent black bar at the bottom for readability
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 420), (640, 480), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 2. Draw the text (split into two lines if it's long)
        if len(text) > 75:
            # Simple text wrapping
            split_idx = text[:75].rfind(' ')
            if split_idx == -1: split_idx = 75
            line1 = text[:split_idx]
            line2 = text[split_idx:].strip()
            cv2.putText(frame, line1, (10, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, line2, (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            cv2.putText(frame, text, (10, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 3. Encode and stream
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return """
    <html>
        <head>
            <title>IntelliMake Research Lab</title> 
            <title>LLM Vision Demo</title>
            <style>
                body { background-color: #222; color: white; text-align: center; font-family: sans-serif; }
                img { border: 2px solid #4285F4; border-radius: 8px; margin-top: 20px; box-shadow: 0 4px 15px rgba(66, 133, 244, 0.4); }
                .badge { background: #4285F4; color: white; padding: 5px 10px; border-radius: 5px; font-weight: bold; }
            </style>
        </head>
        <body>
            <h1>IntelliMake Research Lab - <span class="badge">LLM Vision Demo</span></h1>
            <img src="/video_feed" width="640" height="480" />
            <p>Phase 3: Live Semantic Scene Description</p>
        </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # Start the background Gemini Agent thread
    threading.Thread(target=gemini_worker, daemon=True).start()
    
    print("Starting Flask server on port 5002...")
    app.run(host='0.0.0.0', port=5002, threaded=True)