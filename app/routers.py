import asyncio
import io
import shutil
import tempfile
from pathlib import Path

from PIL import Image
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask

from app.config import (
    BREEDS_LIST_PATH,
    DETECTOR_MODEL_PATH,
    IMG_MAX_FILE_MB,
    MODEL_PATH,
    SEG_MODEL_PATH,
    VIDEO_MAX_FILE_MB,
)
from app.detector import DogDetector
from app.model import DogBreedClassifier
from app.pipeline import analyze_image
from app.segmenter import DogSegmenter
from app.utils import pil_image_to_bgr
from app.video import VideoProcessor

router = APIRouter()

HTML_PATH = Path(__file__).resolve().parent.parent / "templates" / "index.html"

# Модели создаются при первом запросе и живут в памяти до остановки сервера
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


def _decode_image(contents: bytes):
    """Байты файла -> BGR-массив; битый или неизвестный формат -> 400, а не 500."""
    try:
        return pil_image_to_bgr(Image.open(io.BytesIO(contents)))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать изображение - поддерживаются JPG, PNG, WEBP, BMP, TIFF, GIF")


@router.get("/")
async def home():
    """Страница веб-интерфейса (templates/index.html)."""
    return FileResponse(HTML_PATH)


@router.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Полный анализ фото: детекция -> границы -> порода + размеченное фото (base64)."""
    contents = await file.read()
    if len(contents) > IMG_MAX_FILE_MB * 1024 * 1024:
        return JSONResponse(status_code=413, content={"error": f"Файл больше {IMG_MAX_FILE_MB} МБ"})
    image_bgr = _decode_image(contents)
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
    try:
        stats = await asyncio.to_thread(processor.process_file, src, dst)
    except ValueError as e:
        shutil.rmtree(tmp_dir, True)  # битый/длинный файл - понятная ошибка вместо 500
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception:
        shutil.rmtree(tmp_dir, True)
        return JSONResponse(status_code=400, content={"error": "Не удалось обработать видео"})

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
