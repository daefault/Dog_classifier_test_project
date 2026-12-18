"""Сегментация собаки: U-Net (энкодер MobileNetV2 + свой декодер).
Модель обучена в notebooks/train_segmentation.ipynb -> models/seg_model.keras.
"""

import cv2
import numpy as np
import tensorflow as tf

from app.config import SEG_MODEL_PATH, SEG_INPUT_SIZE, SEG_CONF_THRESHOLD


class DogSegmenter:
    """Строит маску собаки для фрагмента фото. В конструкторе загружает веса."""

    def __init__(self):
        if not SEG_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Нет файла models/seg_model.keras - обучите его "
                "в notebooks/train_segmentation.ipynb (Google Colab)."
            )
        print("Загрузка сегментатора:", SEG_MODEL_PATH)
        # compile=False: для инференса не нужны функции потерь из ноутбука
        self.model = tf.keras.models.load_model(SEG_MODEL_PATH, compile=False)

    def segment(self, crop_bgr) -> np.ndarray:
        """Маска собаки для фрагмента фото: массив (H, W) из 0 и 255."""
        h, w = crop_bgr.shape[:2]

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (SEG_INPUT_SIZE, SEG_INPUT_SIZE))
        x = tf.keras.applications.mobilenet_v2.preprocess_input(resized.astype(np.float32))

        prob = np.squeeze(self.model.predict(x[None, ...], verbose=0)[0])
        prob = cv2.resize(prob, (w, h))  # маску растягиваем обратно в размер фрагмента
        return (prob >= SEG_CONF_THRESHOLD).astype(np.uint8) * 255
