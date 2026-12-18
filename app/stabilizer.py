"""Стабилизация предсказаний породы на видео.

Кадры анализируются независимо, и без постобработки подпись породы «дрожит»
от кадра к кадру (собака поворачивается, смаз движения, освещение). Стабилизатор:

  1) сопоставляет собак между анализируемыми кадрами по IoU рамок - у каждой
     собаки свой трек со своей историей предсказаний;
  2) усредняет вероятности за последние STAB_WINDOW кадров (~1.25 с при 8
     кадрах/с) - процент в подписи не прыгает;
  3) меняет породу только если кандидат обгоняет текущую на STAB_SWITCH_MARGIN
     STAB_CONFIRM_FRAMES кадров подряд (гистерезис);
  4) сглаживает рамку экспоненциальным средним (EMA);
  5) трек живёт STAB_LOST_LIMIT кадров без детекций (короткое заслонение
     не сбрасывает подпись).

На вход - список собак из app.pipeline.find_dogs (со служебным полем _probs),
на выход - тот же список с «успокоенными» породой, уверенностью и рамкой.
"""

from collections import deque

import numpy as np

from app.config import (
    STAB_BBOX_ALPHA,
    STAB_CONFIRM_FRAMES,
    STAB_IOU_THRESHOLD,
    STAB_LOST_LIMIT,
    STAB_SWITCH_MARGIN,
    STAB_WINDOW,
)


def iou(a, b) -> float:
    """Пересечение по объединению двух рамок (x1, y1, x2, y2): 0 - не пересекаются, 1 - совпадают."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _Track:
    """Трек одной собаки: история вероятностей + сглаженная рамка."""

    def __init__(self, probs, bbox, window_size):
        self.window = deque(maxlen=window_size)
        if probs is not None:
            self.window.append(probs)
        self.label = int(np.argmax(probs)) if probs is not None else None
        self.pending_label = None  # кандидат на смену породы
        self.pending_count = 0     # сколько кадров кандидат «держится»
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.lost = 0              # кадров без детекции подряд


class BreedStabilizer:
    """Сопоставляет собак между кадрами и сглаживает их предсказания.

    names_fn - функция «индекс породы -> (русское название, английское)»,
    обычно метод classifier.breed_names. Параметры - константы STAB_* из
    app/config.py. Использование (см. app/video.py):

        st = BreedStabilizer(names_fn=...)
        dogs = st.update(find_dogs(frame, ...))  # каждый анализируемый кадр
    """

    def __init__(
        self,
        names_fn=None,
        window: int = STAB_WINDOW,
        switch_margin: float = STAB_SWITCH_MARGIN,
        confirm_frames: int = STAB_CONFIRM_FRAMES,
        iou_threshold: float = STAB_IOU_THRESHOLD,
        lost_limit: int = STAB_LOST_LIMIT,
        bbox_alpha: float = STAB_BBOX_ALPHA,
    ):
        self.names_fn = names_fn
        self.window = max(1, int(window))
        self.switch_margin = float(switch_margin)
        self.confirm_frames = max(1, int(confirm_frames))
        self.iou_threshold = float(iou_threshold)
        self.lost_limit = max(0, int(lost_limit))
        self.bbox_alpha = float(bbox_alpha)
        self._tracks = []
        self.total_switches = 0  # сколько раз подпись породы сменилась (статистика)

    def _smooth_label(self, track) -> None:
        """Обновляет label трека по усреднённому окну (с гистерезисом)."""
        mean_probs = np.mean(track.window, axis=0)
        top = int(np.argmax(mean_probs))

        if track.label is None:
            track.label = top
            return

        if top == track.label:
            track.pending_label = None
            track.pending_count = 0
            return

        # кандидат обгоняет текущую породу с запасом?
        if mean_probs[top] >= mean_probs[track.label] + self.switch_margin:
            if track.pending_label == top:
                track.pending_count += 1
            else:
                track.pending_label = top
                track.pending_count = 1
            if track.pending_count >= self.confirm_frames:
                track.label = top
                track.pending_label = None
                track.pending_count = 0
                self.total_switches += 1
        else:
            track.pending_label = None
            track.pending_count = 0

    def _apply_to_dog(self, dog: dict, track) -> None:
        """Пишет сглаженные породу, уверенность и рамку в словарь собаки."""
        if track.window:
            self._smooth_label(track)
            mean_probs = np.mean(track.window, axis=0)
            if track.label is not None:
                dog["confidence"] = float(mean_probs[track.label])
                if self.names_fn is not None:
                    breed_ru, breed_en = self.names_fn(track.label)
                    if breed_ru:
                        dog["breed_ru"] = breed_ru
                    if breed_en:
                        dog["breed_en"] = breed_en

        # EMA рамки: новая = alpha * текущая + (1 - alpha) * прошлая
        new_bbox = np.asarray(dog["bbox"], dtype=np.float32)
        track.bbox = self.bbox_alpha * new_bbox + (1.0 - self.bbox_alpha) * track.bbox
        b = track.bbox
        dog["bbox"] = (
            int(round(float(b[0]))),
            int(round(float(b[1]))),
            int(round(float(b[2]))),
            int(round(float(b[3]))),
        )

    def update(self, dogs: list[dict]) -> list[dict]:
        """Стабилизирует предсказания текущего анализируемого кадра.

        dogs - список из app.pipeline.find_dogs (может быть пустым: треки
        тогда «стареют», но живут). Возвращает тот же список с обновлёнными
        breed_ru/breed_en, confidence и bbox.
        """
        if not self._tracks:
            # первый кадр (или все треки умерли): просто создаём треки
            for dog in dogs:
                track = _Track(dog.get("_probs"), dog["bbox"], self.window)
                self._tracks.append(track)
                self._apply_to_dog(dog, track)
                track.lost = 0
            return dogs

        # 1. Сопоставление рамок с треками по IoU (сначала самые сильные пары)
        pairs = []
        for ti, track in enumerate(self._tracks):
            for di, dog in enumerate(dogs):
                score = iou(track.bbox, dog["bbox"])
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)

        used_tracks = set()
        used_dogs = set()
        for _score, ti, di in pairs:
            if ti in used_tracks or di in used_dogs:
                continue
            used_tracks.add(ti)
            used_dogs.add(di)
            track = self._tracks[ti]
            probs = dogs[di].get("_probs")
            if probs is not None:
                track.window.append(probs)
            self._apply_to_dog(dogs[di], track)
            track.lost = 0

        # 2. Новые собаки, которых не с чем было сопоставить
        for di, dog in enumerate(dogs):
            if di not in used_dogs:
                track = _Track(dog.get("_probs"), dog["bbox"], self.window)
                self._tracks.append(track)
                self._apply_to_dog(dog, track)
                track.lost = 0

        # 3. Треки без пары «стареют»: живут ещё lost_limit кадров, потом удаляются
        alive = []
        for ti, track in enumerate(self._tracks):
            if ti in used_tracks:
                alive.append(track)
            else:
                track.lost += 1
                if track.lost <= self.lost_limit:
                    alive.append(track)
        self._tracks = alive

        return dogs
