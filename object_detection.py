import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

PHONE_STREAM_URL = "http://10.120.104.70:8080/video"

WEBCAM_INDEX      = 0          
MODEL_WEIGHTS     = "yolov8n.pt"
CONFIDENCE_THRESH = 0.40        
IOU_THRESH        = 0.50        
TRACKER_CONFIG    = "bytetrack.yaml"  
FRAME_WIDTH       = 1280        
FRAME_HEIGHT      = 720         

BOX_THICKNESS     = 2           
FONT              = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE        = 0.6
FONT_THICKNESS    = 2
LABEL_PADDING     = 6           
FPS_COLOR         = (0, 255, 0) 

np.random.seed(42)
PALETTE = np.random.randint(100, 255, size=(80, 3), dtype=np.uint8).tolist()

def get_color(class_id: int) -> tuple:
    color = PALETTE[class_id % len(PALETTE)]
    return (int(color[0]), int(color[1]), int(color[2]))

def draw_detection(frame: np.ndarray,
                   x1: int, y1: int, x2: int, y2: int,
                   track_id: int,
                   class_name: str,
                   confidence: float,
                   color: tuple) -> None:

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

    label = f"ID:{track_id}  {class_name}  {confidence * 100:.1f}%"

    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)

    label_y_top    = y1 - text_h - 2 * LABEL_PADDING
    label_y_bottom = y1

    if label_y_top < 0:          
        label_y_top    = y1
        label_y_bottom = y1 + text_h + 2 * LABEL_PADDING

    cv2.rectangle(
        frame,
        (x1, label_y_top),
        (x1 + text_w + 2 * LABEL_PADDING, label_y_bottom),
        color,
        thickness=cv2.FILLED,
    )

    cv2.putText(
        frame,
        label,
        (x1 + LABEL_PADDING, label_y_bottom - LABEL_PADDING),
        FONT,
        FONT_SCALE,
        (255, 255, 255),    
        FONT_THICKNESS,
        cv2.LINE_AA,        
    )

def open_webcam(index: int = 0) -> cv2.VideoCapture:
    print(f"[INFO] Opening webcam (index={index}) …")
    cap = cv2.VideoCapture(PHONE_STREAM_URL)

    if not cap.isOpened():
        sys.exit(
            f"[ERROR] Cannot open webcam at index {index}.\n"
            "        • Make sure no other application is using the camera.\n"
            "        • Try a different index (1, 2, …) for an external webcam.\n"
            "        • Check OS camera permissions."
        )

    if FRAME_WIDTH > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    if FRAME_HEIGHT > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    ok, _ = cap.read()
    if not ok:
        cap.release()
        sys.exit(
            "[ERROR] Webcam opened but could not read the first frame.\n"
            "        The device may be busy or malfunctioning."
        )

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Webcam ready — resolution: {actual_w}×{actual_h}")
    return cap

def load_model(weights: str) -> YOLO:
    print(f"[INFO] Loading YOLOv8 model: {weights} …")
    model = YOLO(weights)

    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    model.predict(dummy, verbose=False)

    print(f"[INFO] Model loaded — {len(model.names)} COCO classes available.")
    return model

def process_frame(model: YOLO, frame: np.ndarray) -> tuple[np.ndarray, int]:

    results = model.track(
        source=frame,
        conf=CONFIDENCE_THRESH,
        iou=IOU_THRESH,
        persist=True,           
        tracker=TRACKER_CONFIG,
        verbose=False,
    )

    result = results[0]         

    boxes      = result.boxes   
    obj_count  = 0

    if boxes is not None and len(boxes) > 0:

        coords      = boxes.xyxy.cpu().numpy().astype(int)   
        track_ids   = boxes.id                               
        class_idxs  = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()

        if track_ids is not None:
            ids = track_ids.cpu().numpy().astype(int).tolist()
        else:
            ids = list(range(len(coords)))   

        for (x1, y1, x2, y2), tid, cls_idx, conf in zip(coords, ids, class_idxs, confidences):

            class_name = model.names[cls_idx]   
            color      = get_color(cls_idx)     

            draw_detection(frame, x1, y1, x2, y2, tid, class_name, conf, color)
            obj_count += 1

    return frame, obj_count

def draw_fps_overlay(frame: np.ndarray, fps: float, obj_count: int) -> None:
    h, w = frame.shape[:2]
    banner = f"FPS: {fps:5.1f}   Objects: {obj_count}"

    (text_w, text_h), _ = cv2.getTextSize(banner, FONT, 0.65, 2)
    margin = 10

    rx2 = w - margin
    rx1 = rx2 - text_w - 2 * LABEL_PADDING
    ry1 = margin
    ry2 = ry1 + text_h + 2 * LABEL_PADDING

    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)   

    cv2.putText(
        frame, banner,
        (rx1 + LABEL_PADDING, ry2 - LABEL_PADDING),
        FONT, 0.65, FPS_COLOR, 2, cv2.LINE_AA,
    )

def main() -> None:
    cap   = open_webcam(WEBCAM_INDEX)
    model = load_model(MODEL_WEIGHTS)

    window_name = "CodeAlpha — Object Detection & Tracking  [press Q to quit]"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  
    cv2.resizeWindow(window_name, 1280, 720)

    print("\n[INFO] Stream started. Press  Q  in the display window to stop.\n")

    fps_avg   = 0.0
    fps_alpha = 0.1            
    t_prev    = time.perf_counter()

    while True:

        ok, frame = cap.read()

        if not ok:
            print("[WARN] Dropped frame — retrying …")
            continue

        annotated_frame, obj_count = process_frame(model, frame)

        t_now   = time.perf_counter()
        fps_raw = 1.0 / max(t_now - t_prev, 1e-9)  
        fps_avg = fps_alpha * fps_raw + (1 - fps_alpha) * fps_avg
        t_prev  = t_now

        draw_fps_overlay(annotated_frame, fps_avg, obj_count)

        cv2.imshow(window_name, annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            print("\n[INFO] 'Q' pressed — shutting down …")
            break

    cap.release()           
    cv2.destroyAllWindows() 
    print("[INFO] Resources released. Goodbye!")

if __name__ == "__main__":
    main()