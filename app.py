from flask import Flask, Response, render_template
import cv2
import time
from ultralytics import YOLO

app = Flask(__name__)

# ── Load model ─────────────────────────────────
model = YOLO("yolov8s.pt")
cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # ── Run Detection ──────────────────────────
            results = model(frame, conf=0.5, verbose=False)
            
            # Use YOLOv8's built-in plot() for quick visualization
            # It returns a numpy array (BGR image)
            annotated_frame = results[0].plot()
            
            # FPS Calculation (Simple)
            cv2.putText(annotated_frame, "Flask Stream", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Encode as JPEG
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()
            
            # Yield as multipart stream
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    """Video streaming home page."""
    return render_template('index.html')

if __name__ == '__main__':
    # Add host='0.0.0.0' to make it accessible over the network
    app.run(debug=True, port=5000)
