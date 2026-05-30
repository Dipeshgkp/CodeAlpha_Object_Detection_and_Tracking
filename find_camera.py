"""
Camera Diagnostic Script
Run this to find which index your webcam is available on.
"""
import cv2

print("Scanning camera indices 0 to 5...\n")

found = []
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # CAP_DSHOW = Windows DirectShow backend
    if cap.isOpened():
        ok, frame = cap.read()
        if ok:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  [FOUND] Index {i} is working  —  resolution: {w}x{h}")
            found.append(i)
        else:
            print(f"  [OPEN but no frame] Index {i}")
        cap.release()
    else:
        print(f"  [NOT found] Index {i}")

print()
if found:
    print(f"Use WEBCAM_INDEX = {found[0]} in the main script.")
else:
    print("No working camera found. Check Windows camera permissions:")
    print("  Settings -> Privacy & Security -> Camera -> Allow apps to access your camera  ON")