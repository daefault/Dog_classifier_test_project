import numpy as np
from PIL import Image


def pil_image_to_bgr(image: Image.Image) -> np.ndarray:
    """PIL-изображение -> numpy-массив BGR (формат, который ждёт cv2 и YOLO)."""
    rgb = np.array(image.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])
