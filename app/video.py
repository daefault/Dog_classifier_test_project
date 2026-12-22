import time
from pathlib import Path

import cv2
import numpy as np
import imageio.v2 as imageio

from app.config import (
    VIDEO_ANALYSIS_FPS,
    VIDEO_FULL_EVERY,
    VIDEO_MAX_ANALYZED_FRAMES,
    VIDEO_MAX_DURATION_S,
    VIDEO_MAX_SIDE,
)
from app.pipeline import draw_detections, find_dogs
from app.stabilizer import BreedStabilizer

# Перенос разметки на промежуточные кадры оптическим потоком (Lucas-Kanade):
# нейросети там не работают, без переноса разметка «замирает» на месте
FLOW_SCALE = 0.5            # поток считаем на кадрах, уменьшенных в 2 раза (быстрее)
FLOW_MAX_CORNERS = 64       # сколько «уголков» искать внутри рамки собаки
FLOW_MIN_POINTS = 8         # меньше надёжных точек - сдвиг не применяем
FLOW_MAX_SHIFT_FRAC = 0.12  # максимальный сдвиг разметки за кадр (доля стороны кадра)
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


class VideoProcessor:
    """Обрабатывает видеофайл детектором и классификатором.

    Сегментация в видео НЕ используется (маска на видео неустойчива - она
    осталась только в режиме фото): на каждом анализируемом кадре детектор
    обновляет рамку, классификатор - породу, стабилизатор сглаживает подпись.
    """

    def __init__(self, detector, segmenter, classifier):
        self.detector = detector
        self.segmenter = segmenter
        self.classifier = classifier

    @staticmethod
    def _target_size(w: int, h: int, max_side: int) -> tuple[int, int]:
        scale = min(1.0, max_side / max(w, h))
        w2 = max(2, int(w * scale) // 2 * 2)
        h2 = max(2, int(h * scale) // 2 * 2)
        return w2, h2

    @staticmethod
    def _safe_fps(fps: float) -> float:
        if fps is None or fps != fps or fps < 1.0 or fps > 120.0:  # fps != fps => NaN
            return 25.0
        return float(fps)

    @staticmethod
    def _gray_small(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
        """Кадр в оттенках серого, уменьшенный для расчёта оптического потока."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray

    @staticmethod
    def _shift_dogs(prev_small: np.ndarray | None, cur_small: np.ndarray,
                    dogs: list[dict], frame_w: int, frame_h: int) -> list[dict]:
        """Сдвигает разметку за движением собак.

        Вектор сдвига - медиана смещений «уголков» Lucas-Kanade внутри рамки
        (так двигается сама собака); сдвиг ограничен максимумом, а собака,
        ушедшая за край кадра, выбрасывается из разметки.
        """
        if prev_small is None or not dogs:
            return dogs
        inv = 1.0 / FLOW_SCALE
        max_dx = frame_w * FLOW_MAX_SHIFT_FRAC
        max_dy = frame_h * FLOW_MAX_SHIFT_FRAC
        shifted = []
        for dog in dogs:
            x1, y1, x2, y2 = dog["bbox"]
            sx1, sy1 = int(x1 * FLOW_SCALE), int(y1 * FLOW_SCALE)
            sx2, sy2 = int(x2 * FLOW_SCALE), int(y2 * FLOW_SCALE)
            if sx2 - sx1 < 4 or sy2 - sy1 < 4:
                shifted.append(dog)  # рамка слишком мала - поток не считается
                continue

            roi = np.zeros_like(prev_small)
            roi[sy1:sy2, sx1:sx2] = 255
            corners = cv2.goodFeaturesToTrack(
                prev_small, maxCorners=FLOW_MAX_CORNERS, qualityLevel=0.01,
                minDistance=4, blockSize=7, mask=roi)
            if corners is None or len(corners) < FLOW_MIN_POINTS:
                shifted.append(dog)
                continue

            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_small, cur_small, corners, None, **LK_PARAMS)
            ok = st.flatten() == 1
            d = nxt.reshape(-1, 2)[ok].astype(np.float32) - corners.reshape(-1, 2)[ok]
            if len(d) < FLOW_MIN_POINTS:
                shifted.append(dog)
                continue

            dx = float(np.clip(np.median(d[:, 0]) * inv, -max_dx, max_dx))
            dy = float(np.clip(np.median(d[:, 1]) * inv, -max_dy, max_dy))

            nx1 = int(np.clip(x1 + dx, 0, frame_w - 3))
            ny1 = int(np.clip(y1 + dy, 0, frame_h - 3))
            nx2 = int(np.clip(x2 + dx, nx1 + 2, frame_w - 1))
            ny2 = int(np.clip(y2 + dy, ny1 + 2, frame_h - 1))
            if nx2 - nx1 < 8 or ny2 - ny1 < 8:  # собака ушла за край кадра
                continue

            dog["bbox"] = (nx1, ny1, nx2, ny2)
            shifted.append(dog)
        return shifted

    def _analyze_frame(self, frame_bgr: np.ndarray, stabilizer: BreedStabilizer,
                       full: bool = True) -> tuple[np.ndarray, list[dict]]:
        """Пайплайн по одному кадру + стабилизация + отрисовка.

        full=False запускает только детектор: породу переносит стабилизатор
        из своей истории. segment=False отключает сегментацию (в видео маска
        не рисуется). Возвращает (размеченный кадр, список собак).
        """
        dogs = find_dogs(frame_bgr, self.detector, self.segmenter,
                         self.classifier, full=full, segment=False)
        dogs = stabilizer.update(dogs)
        annotated = draw_detections(frame_bgr, dogs) if dogs else frame_bgr
        return annotated, dogs

    def process_file(self, src: Path, dst: Path) -> dict:
        t0 = time.time()
        cap = cv2.VideoCapture(str(src))
        fps = self._safe_fps(cap.get(cv2.CAP_PROP_FPS))
        n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if n_src > 0 and n_src / fps > VIDEO_MAX_DURATION_S + 0.5:
            raise ValueError(f"Видео длиннее {VIDEO_MAX_DURATION_S} с - обрежьте ролик")

        step = max(1, int(round(fps / VIDEO_ANALYSIS_FPS)))

        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Не удалось прочитать кадры видео")
        if w <= 0 or h <= 0:
            h, w = frame.shape[:2]
        out_w, out_h = self._target_size(w, h, VIDEO_MAX_SIDE)

        max_written = int(fps * VIDEO_MAX_DURATION_S)  # страховка от битых метаданных
        writer = imageio.get_writer(
            str(dst),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",   # совместимость со всеми плеерами
            macro_block_size=1,      # размер кадра задаём сами (чётный)
            ffmpeg_log_level="error",
        )
        stabilizer = BreedStabilizer(names_fn=self.classifier.breed_names)

        frames_written = 0
        frames_analyzed = 0
        last_dogs = None   # последняя разметка - её рисуем на промежуточных кадрах
        prev_small = None  # серый уменьшенный предыдущий кадр (для оптического потока)
        try:
            while frames_written < max_written:
                if frames_written > 0:  # первый кадр уже прочитан
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                cur_small = self._gray_small(frame, FLOW_SCALE)

                # анализируем каждый step-й кадр (детектор + раз в VIDEO_FULL_EVERY
                # классификатор), на промежуточных - перенос разметки потоком
                if frames_written % step == 0 and frames_analyzed < VIDEO_MAX_ANALYZED_FRAMES:
                    annotated, dogs = self._analyze_frame(
                        frame, stabilizer, full=frames_analyzed % VIDEO_FULL_EVERY == 0)
                    last_dogs = dogs
                    frames_analyzed += 1
                elif last_dogs:
                    # промежуточный кадр: рамка и подпись следуют за собакой
                    last_dogs = self._shift_dogs(
                        prev_small, cur_small, last_dogs, out_w, out_h)
                    annotated = draw_detections(frame, last_dogs) if last_dogs else frame
                else:
                    annotated = frame

                # imageio ждёт RGB, у OpenCV кадры BGR
                writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                frames_written += 1
                prev_small = cur_small
        finally:
            cap.release()
            writer.close()

        return {
            "frames_written": frames_written,
            "frames_analyzed": frames_analyzed,
            "analysis_step": step,
            "fps": fps,
            "width": out_w,
            "height": out_h,
            "processing_time_s": round(time.time() - t0, 1),
            "codec": "h264",
            "label_switches": stabilizer.total_switches,
        }
