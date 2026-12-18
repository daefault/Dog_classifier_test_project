import asyncio
import cv2
import io
import shutil
import tempfile
from pathlib import Path

from PIL import Image
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from app.config import (
    BBOX_MARGIN,
    BREEDS_LIST_PATH,
    DETECTOR_MODEL_PATH,
    MODEL_PATH,
    SEG_MODEL_PATH,
    VIDEO_MAX_FILE_MB,
)
from app.detector import DogDetector
from app.model import DogBreedClassifier
from app.pipeline import analyze_image, clamp_bbox, expand_bbox
from app.segmenter import DogSegmenter
from app.utils import pil_image_to_bgr
from app.video import VideoProcessor

router = APIRouter()

HTML_PATH = Path(__file__).resolve().parent.parent / "templates" / "index.html"

# Модели создаются при первом запросе и живут в памяти до остановки сервера:
# грузить их заново на каждый запрос было бы слишком медленно
_detector = None
_segmenter = None
_classifier = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = DogDetector()
    return _detector


def get_segmenter():
    global _segmenter
    if _segmenter is None:
        _segmenter = DogSegmenter()
    return _segmenter


def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = DogBreedClassifier()
    return _classifier


@router.get("/")
async def home():
    """Страница веб-интерфейса (templates/index.html)."""
    return FileResponse(HTML_PATH)


@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Топ-5 пород для самой уверенно найденной на фото собаки.

    Область для классификации вырезается так же, как в /analyze
    (рамка детектора + 15% запаса), поэтому оба раздела отвечают одинаково.
    """
    contents = await file.read()
    image_bgr = pil_image_to_bgr(Image.open(io.BytesIO(contents)))
    dogs = get_detector().detect(image_bgr)
    if not dogs:
        return JSONResponse(status_code=404, content={"error": "Собака на фото не найдена"})
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = expand_bbox(clamp_bbox(dogs[0]["bbox"], img_w, img_h), BBOX_MARGIN, img_w, img_h)
    crop = Image.fromarray(cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    return get_classifier().predict(crop)


@router.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Полный анализ фото: детекция -> границы -> порода + размеченное фото (base64)."""
    contents = await file.read()
    image_bgr = pil_image_to_bgr(Image.open(io.BytesIO(contents)))
    return analyze_image(image_bgr, get_detector(), get_segmenter(), get_classifier())


@router.post("/analyze_video")
async def analyze_video(file: UploadFile = File(...)):
    """Анализ видео по кадрам; в ответе - готовое mp4 с разметкой."""
    contents = await file.read()
    if len(contents) > VIDEO_MAX_FILE_MB * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"error": f"Видео больше {VIDEO_MAX_FILE_MB} МБ - обрежьте ролик"},
        )

    # файлы складываем во временную папку и удаляем её после отправки ответа
    tmp_dir = Path(tempfile.mkdtemp(prefix="dogs_video_"))
    src = tmp_dir / f"input{Path(file.filename or '').suffix.lower() or '.mp4'}"
    dst = tmp_dir / "annotated.mp4"
    src.write_bytes(contents)

    processor = VideoProcessor(get_detector(), get_segmenter(), get_classifier())
    stats = await asyncio.to_thread(processor.process_file, src, dst)

    return FileResponse(
        dst,
        media_type="video/mp4",
        filename="dogs_analyzed.mp4",
        headers={
            "X-Video-Frames": str(stats["frames_written"]),
            "X-Video-Analyzed": str(stats["frames_analyzed"]),
            "X-Video-Time-S": str(stats["processing_time_s"]),
        },
        background=BackgroundTask(shutil.rmtree, tmp_dir, True),
    )


@router.get("/health")
async def health_check():
    """Найдены ли файлы всех трёх моделей (быстрая проверка перед показом)."""
    return {
        "classifier": MODEL_PATH.exists() and BREEDS_LIST_PATH.exists(),
        "detector": DETECTOR_MODEL_PATH.exists(),
        "segmenter": SEG_MODEL_PATH.exists(),
    }
