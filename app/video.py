"""Покадровая обработка видео: тот же пайплайн, что и для фото.

Анализируется каждый step-й кадр (step = fps / VIDEO_ANALYSIS_FPS, ~8 кадров/с),
остальные дублируют последнюю разметку. Предсказания стабилизируются во времени
(app/stabilizer.py). Размеченные кадры кодируются в mp4 (H.264 через
imageio-ffmpeg) - такое видео проигрывается прямо в браузере.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import imageio.v2 as imageio

from app.config import (
    VIDEO_ANALYSIS_FPS,
    VIDEO_MAX_ANALYZED_FRAMES,
    VIDEO_MAX_DURATION_S,
    VIDEO_MAX_SIDE,
)
from app.stabilizer import BreedStabilizer


class VideoProcessor:
    """Обрабатывает видеофайл тремя моделями проекта (детектор, сегментатор, классификатор)."""

    def __init__(self, detector, segmenter, classifier):
        self.detector = detector
        self.segmenter = segmenter
        self.classifier = classifier

    @staticmethod
    def _target_size(w: int, h: int, max_side: int) -> tuple[int, int]:
        """Размер кадра после уменьшения: длинная сторона <= max_side.

        Обе стороны делаются чётными - требование кодека H.264 (yuv420p).
        """
        scale = min(1.0, max_side / max(w, h))
        w2 = max(2, int(w * scale) // 2 * 2)
        h2 = max(2, int(h * scale) // 2 * 2)
        return w2, h2

    @staticmethod
    def _safe_fps(fps: float) -> float:
        """В метаданных видео fps бывает сломан (0 или NaN) - тогда ставим 25."""
        if fps is None or fps != fps or fps < 1.0 or fps > 120.0:  # fps != fps => NaN
            return 25.0
        return float(fps)

    def _analyze_frame(self, frame_bgr: np.ndarray, stabilizer: BreedStabilizer) -> tuple[np.ndarray, int]:
        """Пайплайн по одному кадру + стабилизация + отрисовка.

        Возвращает (размеченный кадр, число собак).
        """
        from app.pipeline import draw_detections, find_dogs

        dogs = find_dogs(frame_bgr, self.detector, self.segmenter, self.classifier)
        dogs = stabilizer.update(dogs)
        if dogs:
            return draw_detections(frame_bgr, dogs), len(dogs)
        return frame_bgr, 0

    def process_file(self, src: Path, dst: Path, on_progress=None) -> dict:
        """Обрабатывает видео src и сохраняет размеченную копию в dst.

        on_progress - колбэк (обработано_кадров, всего_кадров) для консоли.
        Возвращает статистику; бросает ValueError, если видео не читается
        или длиннее VIDEO_MAX_DURATION_S.
        """
        t0 = time.time()
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError("Не удалось открыть видео (кодек не поддерживается OpenCV)")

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
        last_annotated = None
        try:
            while frames_written < max_written:
                if frames_written > 0:  # первый кадр уже прочитан
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                # анализируем каждый step-й кадр, остальные дублируют разметку
                if frames_written % step == 0 and frames_analyzed < VIDEO_MAX_ANALYZED_FRAMES:
                    annotated, _ = self._analyze_frame(frame, stabilizer)
                    last_annotated = annotated
                    frames_analyzed += 1
                else:
                    annotated = last_annotated if last_annotated is not None else frame

                # imageio ждёт RGB, у OpenCV кадры BGR
                writer.append_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                frames_written += 1
                if on_progress and frames_written % 50 == 0:
                    on_progress(frames_written, n_src)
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
