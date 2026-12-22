"""Стабилизация предсказаний породы на видео.

Без постобработки подпись «дрожит» от кадра к кадру. Стабилизатор:
сопоставляет собак между кадрами по IoU рамок (два прохода), сглаживает
вероятности пород EMA, меняет породу с гистерезисом (запас + несколько
кадров подряд), сглаживает рамку EMA и держит трек живым STAB_LOST_LIMIT
кадров без детекций (рисуется «призраком»).
"""

import numpy as np

from app.config import (
    STAB_BBOX_ALPHA,
    STAB_CONFIRM_FRAMES,
    STAB_EMA_ALPHA,
    STAB_IOU_THRESHOLD,
    STAB_IOU_THRESHOLD_LOW,
    STAB_LOST_LIMIT,
    STAB_SWITCH_MARGIN,
)


def iou(a, b) -> float:
    """Пересечение по объединению двух рамок (x1, y1, x2, y2): 0 - не пересекаются, 1 - совпадают."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(by2, ay2)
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
    """Трек одной собаки: сглаженные вероятности + сглаженная рамка."""

    def __init__(self, probs, bbox, ema_alpha):
        self.ema_alpha = ema_alpha
        self.ema = None          # EMA вектора вероятностей (по всем породам)
        self.label = None
        if probs is not None:
            self.ema = np.asarray(probs, dtype=np.float32)
            self.label = int(np.argmax(self.ema))
        self.pending_label = None  # кандидат на смену породы
        self.pending_count = 0     # сколько кадров кандидат «держится»
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.lost = 0              # кадров без детекции подряд

    def add_probs(self, probs) -> None:
        """EMA-сглаживание: new = alpha * новый_кадр + (1 - alpha) * история."""
        p = np.asarray(probs, dtype=np.float32)
        if self.ema is None:
            self.ema = p
        else:
            self.ema = self.ema_alpha * p + (1.0 - self.ema_alpha) * self.ema


class BreedStabilizer:
    """Сопоставляет собак между кадрами и сглаживает их предсказания.

    names_fn - «индекс породы -> (русское, английское)», обычно
    classifier.breed_names; параметры - константы STAB_* из app/config.py.
    """

    def __init__(
        self,
        names_fn=None,
        ema_alpha: float = STAB_EMA_ALPHA,
        switch_margin: float = STAB_SWITCH_MARGIN,
        confirm_frames: int = STAB_CONFIRM_FRAMES,
        iou_threshold: float = STAB_IOU_THRESHOLD,
        iou_threshold_low: float = STAB_IOU_THRESHOLD_LOW,
        lost_limit: int = STAB_LOST_LIMIT,
        bbox_alpha: float = STAB_BBOX_ALPHA,
    ):
        self.names_fn = names_fn
        self.ema_alpha = ema_alpha
        self.switch_margin = switch_margin
        self.confirm_frames = confirm_frames
        self.iou_threshold = iou_threshold
        self.iou_threshold_low = iou_threshold_low
        self.lost_limit = lost_limit
        self.bbox_alpha = bbox_alpha
        self._tracks = []
        self.total_switches = 0  # сколько раз подпись породы сменилась (статистика)

    def _smooth_label(self, track) -> None:
        """Обновляет label трека по сглаженным EMA-вероятностям (с гистерезисом)."""
        top = int(np.argmax(track.ema))

        if track.label is None:
            track.label = top
            return

        if top == track.label:
            track.pending_label = None
            track.pending_count = 0
            return

        # кандидат обгоняет текущую породу с запасом?
        if track.ema[top] >= track.ema[track.label] + self.switch_margin:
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
        if track.ema is not None:
            self._smooth_label(track)
            if track.label is not None:
                dog["confidence"] = float(track.ema[track.label])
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

    def _ghost_dog(self, track, index: int) -> dict:
        """«Призрак»: собака из состояния трека без детекции (только для отрисовки,
        в трекинг следующего кадра не попадает)."""
        x1, y1, x2, y2 = (int(round(float(v))) for v in track.bbox)
        breed_ru = breed_en = None
        confidence = 0.0
        if track.ema is not None and track.label is not None:
            confidence = float(track.ema[track.label])
            if self.names_fn is not None:
                breed_ru, breed_en = self.names_fn(track.label)
        return {
            "index": index,
            "bbox": (x1, y1, x2, y2),
            "det_conf": 0.0,            # признак кадра без детекции
            "breed_ru": breed_ru,
            "breed_en": breed_en,
            "confidence": confidence,
            "has_boundary": False,
            "mask_pct": None,
            "alternatives": [],
            # служебные поля (в JSON не попадают)
            "_mask": None,
            "_contour": None,
            "_crop_xy": (x1, y1),
            "_probs": None,
        }

    def _match(self, dogs: list[dict], used_tracks: set, used_dogs: set,
               threshold: float) -> None:
        """Один проход жадного сопоставления треков с рамками по IoU.

        Сначала самые сильные пары; track.lost=0 и EMA-вероятности обновляются
        только для новых пар (уже сопоставленные треки пропускаются).
        """
        pairs = []
        for ti, track in enumerate(self._tracks):
            if ti in used_tracks:
                continue
            for di, dog in enumerate(dogs):
                if di in used_dogs:
                    continue
                score = iou(track.bbox, dog["bbox"])
                if score >= threshold:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)

        for _score, ti, di in pairs:
            if ti in used_tracks or di in used_dogs:
                continue
            used_tracks.add(ti)
            used_dogs.add(di)
            track = self._tracks[ti]
            probs = dogs[di].get("_probs")
            if probs is not None:
                track.add_probs(probs)
            self._apply_to_dog(dogs[di], track)
            track.lost = 0

    def update(self, dogs: list[dict]) -> list[dict]:
        """Стабилизирует предсказания текущего анализируемого кадра.

        dogs может быть пустым: треки «стареют», но живут; для треков без
        детекции добавляются «призраки», чтобы разметка не мигала.
        """
        if not self._tracks:
            # первый кадр (или все треки умерли): просто создаём треки
            for dog in dogs:
                track = _Track(dog.get("_probs"), dog["bbox"], self.ema_alpha)
                self._tracks.append(track)
                self._apply_to_dog(dog, track)
                track.lost = 0
            return dogs

        # 1. Сопоставление рамок с треками по IoU: два прохода (обычный порог,
        #    затем пониженный - при быстром движении IoU заметно падает)
        used_tracks: set = set()
        used_dogs: set = set()
        self._match(dogs, used_tracks, used_dogs, self.iou_threshold)
        if len(used_dogs) < len(dogs) and len(used_tracks) < len(self._tracks):
            self._match(dogs, used_tracks, used_dogs, self.iou_threshold_low)

        # 2. Новые собаки, которых не с чем было сопоставить
        for di, dog in enumerate(dogs):
            if di not in used_dogs:
                track = _Track(dog.get("_probs"), dog["bbox"], self.ema_alpha)
                self._tracks.append(track)
                self._apply_to_dog(dog, track)
                track.lost = 0

        # 3. Треки без пары живут ещё lost_limit кадров и рисуются «призраками»
        alive = []
        ghosts = []
        for ti, track in enumerate(self._tracks):
            if ti in used_tracks:
                alive.append(track)
                continue
            track.lost += 1
            if track.lost <= self.lost_limit:
                alive.append(track)
                ghosts.append(track)
        self._tracks = alive

        # 4. «Призраки» для живых треков, оставшихся без детекции на этом кадре
        for track in ghosts:
            dogs.append(self._ghost_dog(track, len(dogs) + 1))

        return dogs
