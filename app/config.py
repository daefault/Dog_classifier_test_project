from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "dog_breed_classifier_final.keras"

# Список 120 пород: порядок строк = порядок выходов классификатора.
# Файл создаёт notebooks/train_classifier.ipynb (Google Colab) и кладётся в data/.
DATA_DIR = BASE_DIR / "data"
BREEDS_LIST_PATH = DATA_DIR / "breeds_list.txt"

IMG_SIZE = 300

# --- Детектор собак (YOLOv8n, дообученный на bbox-разметке Stanford Dogs) ---
# Обучение: notebooks/train_detector.ipynb (Google Colab) -> models/dog_detector.pt
DETECTOR_MODEL_PATH = MODELS_DIR / "dog_detector.pt"
DET_CONF_THRESHOLD = 0.5   # порог уверенности детектора
COCO_CHECK_CONF = 0.5      # порог обычной YOLO при проверке рамок ("это собака?")
MAX_DOGS = 8               # максимум собак, обрабатываемых на одном фото

# --- Сегментатор (U-Net: энкодер MobileNetV2 + свой декодер) ---
# Обучение: notebooks/train_segmentation.ipynb (Google Colab) -> models/seg_model.keras
SEG_MODEL_PATH = MODELS_DIR / "seg_model.keras"
SEG_INPUT_SIZE = 256       # размер входа сегментатора
SEG_CONF_THRESHOLD = 0.5   # порог бинаризации вероятностной маски

# --- Классификация по выделенной области ---
BBOX_MARGIN = 0.15         # расширение рамки детектора перед классификацией (15%)

# --- TTA (test-time augmentation) классификатора ---
# Предсказание усредняется с зеркальной копией кадра: в датасете собаки
# сняты и слева, и справа, поэтому усреднение повышает точность (~+1-2%)
# и делает вероятность стабильнее. Замедляет классификацию в 2 раза.
USE_TTA = True

# --- Стабилизация предсказаний на видео (app/stabilizer.py) ---
# Каждый анализируемый кадр классифицируется независимо, и без пост-
# обработки порода с процентом «скачут» от кадра к кадру (собака
# поворачивается, смаз, изменение освещения). Стабилизатор сглаживает это:
STAB_WINDOW = 10            # окно усреднения вероятностей, анализируемых кадров
                            # (при 8 кадрах/с это ~1.25 секунды видео)
STAB_SWITCH_MARGIN = 0.08   # новая порода должна обгонять текущую в усреднённом
                            # окне хотя бы на этот запас, чтобы сменить подпись
STAB_CONFIRM_FRAMES = 2     # сколько кадров подряд новый лидер должен удерживать
                            # преимущество (защита от одиночных выбросов)
STAB_IOU_THRESHOLD = 0.3    # порог IoU, при котором две рамки считаются одной собакой
STAB_LOST_LIMIT = 4         # сколько кадров трек собаки живёт без детекций
STAB_BBOX_ALPHA = 0.5       # сглаживание рамки: доля новой рамки в EMA

# --- Обработка видео (эндпоинт /analyze_video, app/video.py) ---
# Обрабатывается каждый step-й кадр, step = fps / VIDEO_ANALYSIS_FPS.
# Остальные кадры копируют последнюю разметку (собака не "мигает").
VIDEO_MAX_FILE_MB = 100          # максимальный размер загружаемого видео
VIDEO_MAX_DURATION_S = 60        # максимальная длительность видео
VIDEO_ANALYSIS_FPS = 8           # сколько кадров в секунду реально анализируем
VIDEO_MAX_ANALYZED_FRAMES = 300  # жёсткий лимит анализируемых кадров (защита CPU)
VIDEO_MAX_SIDE = 960             # кадры уменьшаются до этой стороны (скорость)

COCO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"