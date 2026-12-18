"""Детекция собак: YOLOv8n, дообученный на bbox-разметке Stanford Dogs
(notebooks/train_detector.ipynb -> models/dog_detector.pt).
"""

from app.config import COCO_CHECK_CONF, DETECTOR_MODEL_PATH, DET_CONF_THRESHOLD, MAX_DOGS, COCO_MODEL_PATH

# Животные в COCO (обычная YOLO знает их все), dog — класс 16
ANIMAL_CLASSES = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
DOG_CLASS = 16


class DogDetector:
    """Находит всех собак на фото. В конструкторе загружает веса с диска."""

    def __init__(self):
        if not DETECTOR_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Нет файла models/dog_detector.pt - обучите его "
                "в notebooks/train_detector.ipynb (Google Colab)."
            )
        # ultralytics импортируем здесь: библиотека тяжёлая (torch),
        # не будем тормозить импорт всего приложения
        from ultralytics import YOLO

        print("Загрузка детектора:", DETECTOR_MODEL_PATH)
        self.model = YOLO(str(DETECTOR_MODEL_PATH))
        # Наш детектор обучен только на собаках (Stanford Dogs, один класс
        # "dog"), поэтому любое похожее животное — кошку, лошадь — он тоже
        # называет собакой. Каждую рамку проверяет обычная YOLO, обученная на
        # COCO (80 классов, включая все основные виды животных): рамка
        # остаётся, только если самым уверенным животным в ней оказалась
        # собака. При первом запуске веса yolov8n.pt (~6 МБ) скачаются сами
        # и останутся в папке проекта.
        self.coco = YOLO(str(COCO_MODEL_PATH))

    def detect(self, image_bgr) -> list[dict]:
        """Ищет собак: [{"bbox": (x1, y1, x2, y2), "conf": 0.97}, ...] - по убыванию уверенности.

        Рамки, в которых обычная YOLO видит не собаку, отбрасываются (см. _is_dog).
        """
        result = self.model.predict(source=image_bgr, conf=DET_CONF_THRESHOLD, verbose=False)[0]
        dogs = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            crop = image_bgr[int(y1):int(y2), int(x1):int(x2)]
            if crop.size and self._is_dog(crop):
                dogs.append({"bbox": (int(x1), int(y1), int(x2), int(y2)), "conf": float(box.conf[0])})
        dogs.sort(key=lambda d: d["conf"], reverse=True)
        return dogs[:MAX_DOGS]

    def _is_dog(self, crop) -> bool:
        """Собака ли в рамке? Спрашиваем обычную YOLO (COCO, 10 видов животных):
        если самым уверенным животным в рамке оказалась не собака — рамка мимо.
        Животное COCO не распознала вовсе — не спорим с нашим детектором.
        """
        result = self.coco.predict(source=crop, conf=COCO_CHECK_CONF,
                                   classes=ANIMAL_CLASSES, verbose=False)[0]
        if len(result.boxes) == 0:
            return True
        best = max(result.boxes, key=lambda b: float(b.conf[0]))
        return int(best.cls[0]) == DOG_CLASS
