import cv2
import time
import random
import sys
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ── Configuration ──────────────────────────────
CONFIDENCE_THRESHOLD = 0.50
MAX_AGE = 30
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ── Load model and tracker ──────────────────────
try:
    # Upgraded to 'yolov8m.pt' (Medium) for professional-grade accuracy.
    # This model is much more robust than 'nano' or 'small'.
    model = YOLO("yolov8m.pt")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    sys.exit(1)

tracker = DeepSort(max_age=MAX_AGE, n_init=1)
color_map = {}

def get_color(cls):
    """Generates a consistent unique color for each class."""
    if cls not in color_map:
        random.seed(hash(cls) % 1000)
        color_map[cls] = (
            random.randint(80, 255),
            random.randint(80, 255),
            random.randint(80, 255)
        )
    return color_map[cls]

def draw_corners(f, x1, y1, x2, y2, c, s=12, t=3):
    """Draws L-shaped corner accents."""
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        dx = s if cx == x1 else -s
        dy = s if cy == y1 else -s
        cv2.line(f, (cx, cy), (cx + dx, cy), c, t)
        cv2.line(f, (cx, cy), (cx, cy + dy), c, t)

# ── Video Source ────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    sys.exit(1)

cap.set(3, FRAME_WIDTH)
cap.set(4, FRAME_HEIGHT)
prev_time = 0

print("Starting Object Detection & Tracking... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # ── Step 1: Detect ──────────────────────────
    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    dets = []
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls  = model.names[int(box.cls[0])]
            dets.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

    # ── Step 2: Track ──────────────────────────
    tracks = tracker.update_tracks(dets, frame=frame)

    # ── Step 3: Draw ───────────────────────────
    for t in tracks:
        if not t.is_confirmed():
            continue
            
        tid = t.track_id
        x1, y1, x2, y2 = map(int, t.to_ltrb())
        cls  = t.get_det_class() or "object"
        conf = int((t.get_det_conf() or 0) * 100)
        col  = get_color(cls)

        # Tint fill (8% opacity)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, -1)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

        # Main Box & Corners
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        draw_corners(frame, x1, y1, x2, y2, col)

        # Label Text & Background
        lbl = f"ID:{tid} {cls} {conf}%"
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 8, y1), (0, 0, 0), -1)
        cv2.putText(frame, lbl, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

    # ── Step 4: UI Overlays ─────────────────────
    now = time.time()
    fps = 1 / max(now - prev_time, 1e-9)
    prev_time = now
    
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "YOLOv8 + DeepSORT", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # ── Show Frame ──────────────────────────────
    cv2.imshow("Detection & Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
