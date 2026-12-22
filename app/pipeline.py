"""Пайплайн анализа фото: детекция -> сегментация -> классификация -> отрисовка.

Модели передаются снаружи, поэтому пайплайн можно проверить без нейросетевых библиотек.
"""

import base64

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import BBOX_MARGIN

# цвета в формате BGR (cv2)
MASK_FILL_COLOR = (255, 144, 30)   # полупрозрачная заливка маски
CONTOUR_COLOR = (0, 165, 255)      # контур собаки
RECT_COLOR = (0, 200, 0)           # рамка детектора
LABEL_BG_COLOR = (40, 120, 20)     # фон подписи
MASK_MIN_AREA_RATIO = 0.02         # маска меньше 2% области рамки = мусор
MIN_CONTOUR_AREA = 50              # минимальная площадь контура, пиксели


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:  # arial есть только на Windows - на Linux берём DejaVuSans
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def largest_component(mask: np.ndarray) -> np.ndarray | None:
    """Оставляет в маске наибольшую связную область (убирает мелкий «мусор»)."""
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:  # только фон
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == biggest) * 255).astype(np.uint8)


def expand_bbox(bbox, margin: float, img_w: int, img_h: int):
    """Расширяет рамку на margin с каждой стороны, не выходя за границы фото."""
    x1, y1, x2, y2 = bbox
    dx = int((x2 - x1) * margin)
    dy = int((y2 - y1) * margin)
    x1 = max(0, x1 - dx)
    y1 = max(0, y1 - dy)
    x2 = min(img_w - 1, x2 + dx)
    y2 = min(img_h - 1, y2 + dy)
    return x1, y1, x2, y2


def clamp_bbox(bbox, img_w: int, img_h: int):
    """Обрезает рамку по границам изображения."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), img_w - 2))
    y1 = max(0, min(int(y1), img_h - 2))
    x2 = max(x1 + 2, min(int(x2), img_w - 1))
    y2 = max(y1 + 2, min(int(y2), img_h - 1))
    return x1, y1, x2, y2


def _draw_label(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, img_w: int):
    """Рисует подпись породы с подложкой над рамкой."""
    font_size = max(16, min(30, img_w // 40))
    font = _load_font(font_size)
    tx, ty = x, y - font_size - 8
    if ty < 4:  # не помещается над рамкой - рисуем внутри
        ty = y + 6
    l, t, r, b = draw.textbbox((tx, ty), text, font=font)
    draw.rectangle([l - 6, t - 4, r + 6, b + 4], fill=LABEL_BG_COLOR)
    draw.text((tx, ty), text, fill=(255, 255, 255), font=font)


def draw_detections(image_bgr: np.ndarray, dogs: list[dict]) -> np.ndarray:
    """Рисует маски, контуры, рамки и подписи на копии исходного фото.

    Использует служебные поля собак (_mask, _contour), которые
    не попадают в JSON-ответ.
    """
    overlay = image_bgr.copy()

    # 1. Заливка маски и контуры (cv2)
    for dog in dogs:
        mask = dog["_mask"]
        if mask is None:
            continue
        ox, oy = dog["_crop_xy"]
        mh, mw = mask.shape[:2]
        region = overlay[oy:oy + mh, ox:ox + mw]
        m = mask.astype(bool)
        fill = np.array(MASK_FILL_COLOR, dtype=np.float32)
        region[m] = (region[m].astype(np.float32) * 0.6 + fill * 0.4).astype(np.uint8)
        if dog["_contour"] is not None:
            # LINE_AA: контур рисуется со сглаживанием, без «ступенек»
            cv2.drawContours(overlay, [dog["_contour"] + np.array([ox, oy])], -1,
                             CONTOUR_COLOR, 3, cv2.LINE_AA)

    # 2. Рамки детектора (cv2)
    for dog in dogs:
        x1, y1, x2, y2 = dog["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), RECT_COLOR, 2)

    # 3. Подписи с породой (PIL - из-за кириллицы)
    pil = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    img_h, img_w = overlay.shape[:2]
    for dog in dogs:
        if not dog.get("breed_ru"):  # собака только что появилась - породы ещё нет
            continue
        x1, y1, _, _ = dog["bbox"]
        text = f"{dog['breed_ru']} ({dog['confidence'] * 100:.0f}%)"
        _draw_label(draw, text, x1, y1, img_w)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def encode_image_base64(image_bgr: np.ndarray, quality: int = 85, max_side: int = 1280) -> str:
    """Кодирует фото в data-URL (base64 JPEG) для веб-интерфейса."""
    h, w = image_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _json_dog(dog: dict) -> dict:
    """Копия собаки без служебных полей (маска, контур и т.п. - с подчёркивания)."""
    return {k: (list(v) if k == "bbox" else v) for k, v in dog.items() if not k.startswith("_")}


def find_dogs(image_bgr: np.ndarray, detector, segmenter, classifier,
              full: bool = True, segment: bool = True) -> list[dict]:
    """Ищет собак и прогоняет каждую через сегментацию и классификацию.

    Возвращает собак со служебными полями (_mask, _contour, _probs) для
    отрисовки и стабилизации видео; в JSON они не попадают.
    full=False - пропуск тяжёлых моделей (породу подтянет стабилизатор),
    segment=False - отключить только маску (так работает видео).
    """
    img_h, img_w = image_bgr.shape[:2]
    dogs = []
    for det in detector.detect(image_bgr):
        x1, y1, x2, y2 = clamp_bbox(det["bbox"], img_w, img_h)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # На «пропускных» кадрах видео (full=False) тяжёлые модели пропускаются
        mask, contour, mask_pct = None, None, None
        pred = {"top_breed_ru": None, "top_breed_en": None, "confidence": 0.0,
                "other_predictions": [], "probs": None}
        if full:
            if segment:  # видео вызывает с segment=False: граница не рисуется
                # маска собаки внутри рамки; слишком мелкая маска - границ не будет
                comp = largest_component(segmenter.segment(crop))
                if comp is not None:
                    ratio = float(np.count_nonzero(comp)) / comp.size
                    if ratio >= MASK_MIN_AREA_RATIO:
                        mask, mask_pct = comp, ratio
                        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            biggest = max(contours, key=cv2.contourArea)
                            if cv2.contourArea(biggest) >= MIN_CONTOUR_AREA:
                                contour = biggest

            # порода - по расширенной рамке (чуть больше контекста модели)
            cx1, cy1, cx2, cy2 = expand_bbox((x1, y1, x2, y2), BBOX_MARGIN, img_w, img_h)
            cls_crop = image_bgr[cy1:cy2, cx1:cx2]
            pred = classifier.predict(Image.fromarray(cv2.cvtColor(cls_crop, cv2.COLOR_BGR2RGB)),
                                      return_probs=True)

        dogs.append({
            "index": len(dogs) + 1,
            "bbox": (x1, y1, x2, y2),
            "det_conf": det["conf"],
            "breed_ru": pred["top_breed_ru"],
            "breed_en": pred["top_breed_en"],
            "confidence": pred["confidence"],
            "has_boundary": contour is not None,
            "mask_pct": mask_pct,
            "alternatives": [
                {"breed_ru": o["breed_ru"], "breed_en": o["breed_en"], "confidence": o["confidence"]}
                for o in pred["other_predictions"][:2]
            ],
            # служебные поля (в JSON не попадают)
            "_mask": mask,
            "_contour": contour,
            "_crop_xy": (x1, y1),
            "_probs": pred["probs"],
        })
    return dogs


def analyze_image(image_bgr: np.ndarray, detector, segmenter, classifier) -> dict:
    """Полный анализ фото: список собак + размеченное фото в base64."""
    dogs = find_dogs(image_bgr, detector, segmenter, classifier)
    annotated_b64 = None
    if dogs:
        annotated_b64 = encode_image_base64(draw_detections(image_bgr, dogs))
    return {
        "count": len(dogs),
        "dogs": [_json_dog(d) for d in dogs],
        "annotated_image": annotated_b64,
    }
