from typing import Union

import cv2


class VideoSource:
    def __init__(self, source: Union[int, str]) -> None:
        self.source = source
        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open source '{source}'. "
                "Check USB camera connection and permission, or verify the video path."
            )

    def read(self):
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()
