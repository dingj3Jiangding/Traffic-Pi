import time
from typing import Optional, Tuple, Union

import cv2


class VideoSource:
    def __init__(self, source: Union[int, str], backend: str = "auto") -> None:
        self.source = source
        self.backend = backend
        self.cap = None
        self.picam2 = None
        self.backend_name = "unknown"

        if self.backend not in {"auto", "opencv", "picamera2"}:
            raise RuntimeError(
                f"Unsupported backend '{backend}'. Use one of: auto, opencv, picamera2."
            )

        picamera2_errors = []
        should_try_picamera2 = isinstance(source, int) and backend in {"auto", "picamera2"}
        if should_try_picamera2:
            picamera2_ok, error = self._open_picamera2(source)
            if picamera2_ok:
                return
            if error:
                picamera2_errors.append(error)
            if backend == "picamera2":
                detail = picamera2_errors[-1] if picamera2_errors else "unknown error"
                raise RuntimeError(
                    f"Failed to open source '{source}' with picamera2 backend: {detail}"
                )

        self.cap = cv2.VideoCapture(source)
        self.backend_name = "opencv"

        if not self.cap.isOpened():
            detail = (
                f" picamera2 attempt: {picamera2_errors[-1]}"
                if picamera2_errors and backend == "auto"
                else ""
            )
            raise RuntimeError(
                f"Failed to open source '{source}'. "
                "Check USB camera connection and permission, or verify the video path."
                f"{detail}"
            )

    def _open_picamera2(self, source: int) -> Tuple[bool, Optional[str]]:
        try:
            from picamera2 import Picamera2
        except Exception as exc:
            return False, f"picamera2 import failed: {exc}"

        try:
            self.picam2 = Picamera2(camera_num=source)
            config = self.picam2.create_video_configuration(main={"format": "RGB888"})
            self.picam2.configure(config)
            self.picam2.start()
            # Give CSI pipeline a short warmup window.
            time.sleep(0.2)
            self.backend_name = "picamera2"
            return True, None
        except Exception as exc:
            self.picam2 = None
            return False, str(exc)

    def read(self):
        if self.picam2 is not None:
            try:
                frame_rgb = self.picam2.capture_array()
                if frame_rgb is None:
                    return False, None
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                return True, frame_bgr
            except Exception:
                return False, None
        return self.cap.read()

    def release(self) -> None:
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass
            self.picam2 = None
        if self.cap is not None:
            self.cap.release()
