from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "dog_breed_classifier_final.keras"

DATA_DIR = BASE_DIR / "data"
BREEDS_LIST_PATH = DATA_DIR / "breeds_list.txt"

IMG_SIZE = 300

DETECTOR_MODEL_PATH = MODELS_DIR / "dog_detector.pt"
DET_CONF_THRESHOLD = 0.5   # порог уверенности детектора
COCO_CHECK_CONF = 0.5      # порог обычной YOLO при проверке рамок ("это собака?")
MAX_DOGS = 8               # максимум собак, обрабатываемых на одном фото
DETECTOR_IMGSZ = 416       # размер входа YOLO (меньше = быстрее на CPU)

# Сегментатор (U-Net): обучает notebooks/train_segmentation.ipynb -> models/seg_model.keras
SEG_MODEL_PATH = MODELS_DIR / "seg_model.keras"
SEG_INPUT_SIZE = 256       # размер входа сегментатора
SEG_CONF_THRESHOLD = 0.5   # порог бинаризации вероятностной маски

# --- Классификация по выделенной области ---
BBOX_MARGIN = 0.15         # расширение рамки детектора перед классификацией (15%)
IMG_MAX_FILE_MB = 20       # максимальный размер загружаемого фото

# Классификатор раз в VIDEO_FULL_EVERY анализируемых кадров, на остальных породу переносит стабилизатор
VIDEO_FULL_EVERY = 2

# Стабилизация предсказаний на видео (app/stabilizer.py): EMA вероятностей + гистерезис
STAB_EMA_ALPHA = 0.35       # вес нового кадра в EMA (меньше = стабильнее подпись, но инертнее)
STAB_SWITCH_MARGIN = 0.10   # новый лидер в EMA должен обгонять текущую породу на этот запас
STAB_CONFIRM_FRAMES = 3     # сколько кадров подряд кандидат должен удерживать преимущество
STAB_IOU_THRESHOLD = 0.3    # порог IoU, при котором две рамки считаются одной собакой
STAB_IOU_THRESHOLD_LOW = 0.12  # порог второго прохода сопоставления (быстрое движение)
STAB_LOST_LIMIT = 4         # сколько кадров трек собаки живёт без детекций
STAB_BBOX_ALPHA = 0.5       # сглаживание рамки: доля новой рамки в EMA

# Видео (/analyze_video, app/video.py): анализируем VIDEO_ANALYSIS_FPS кадров в секунду,
# промежуточные кадры рисуют разметку, сдвинутую оптическим потоком (без сегментации)
VIDEO_MAX_FILE_MB = 100          # максимальный размер загружаемого видео
VIDEO_MAX_DURATION_S = 60        # максимальная длительность видео
VIDEO_ANALYSIS_FPS = 4           # сколько кадров в секунду реально анализируем
VIDEO_MAX_ANALYZED_FRAMES = 300  # жёсткий лимит анализируемых кадров (защита CPU)
VIDEO_MAX_SIDE = 960             # кадры уменьшаются до этой стороны (скорость)

COCO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"