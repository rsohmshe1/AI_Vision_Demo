#!/bin/bash

# Ensure we load the Gemini API key if it's not set in the GUI environment
if [ -z "$GEMINI_API_KEY" ]; then
    if [ -f "$HOME/.openclaw/.env" ]; then
        # Load environment variables securely
        export $(grep -v '^#' "$HOME/.openclaw/.env" | xargs -d '\n')
    fi
fi

# 1. Start the Flask server in the background
cd /home/intelliaware/.openclaw/workspace/vision_project/src
/usr/bin/python3 detector_llm.py &
SERVER_PID=$!

# 2. Wait a few seconds for the Flask app to fully boot up and bind to port 5002
sleep 5

# 3. Open the Chromium browser to the local video stream
# Note: Added flags to start smoothly, you can add --kiosk here if you want it full screen
chromium http://127.0.0.1:5002 &

# Keep the script running alongside the server
wait $SERVER_PID
