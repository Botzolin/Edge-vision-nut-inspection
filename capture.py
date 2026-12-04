from picamera2 import Picamera2
from libcamera import Transform, controls
import cv2
from pathlib import Path
from datetime import datetime

# Prompt the user for the number of nuts (0-4)
clasa = input("Number of nuts (0-4): ").strip()

if clasa not in {"0", "1", "2", "3", "4"}:
    raise SystemExit("Enter a number from 0 to 4.")

folder = Path(__file__).resolve().parent / "dataset" / clasa
folder.mkdir(parents=True, exist_ok=True)

## Initialize and configure the camera-
camera = Picamera2()

config = camera.create_preview_configuration(
    main={"size": (1280, 720), "format": "RGB888"},
    transform=Transform(hflip=True, vflip=True)
)

camera.configure(config)
camera.set_controls({"AfMode": controls.AfModeEnum.Continuous})
camera.start()

## Capture and save frames from the camera
try:
    while True:
        frame = camera.capture_array()
        cv2.imshow("Captured Frame", frame)
        
        tasta = cv2.waitKey(1) & 0xFF
        
        if tasta == ord("s"):
            
            moment = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            cale = folder / f"captured_frame_{clasa}_{moment}.jpg"

            if cv2.imwrite(str(cale), frame):
                print(f"Salvat: {cale}", flush=True)
            else:
                print(f"Eroare la salvare: {cale}", flush=True)
        elif tasta == ord('q'):
            break
finally:
    cv2.destroyAllWindows()
    camera.stop()
    camera.close()
