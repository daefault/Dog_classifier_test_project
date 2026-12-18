import re

import numpy as np
from PIL import Image
import tensorflow as tf

from app.config import MODEL_PATH, BREEDS_LIST_PATH, IMG_SIZE, USE_TTA
from app.ru_names import RUSSIAN_BREEDS

# переводы в нижнем регистре: чтобы "Black And Tan Coonhound" и
# "Black and Tan Coonhound" находились в словаре одинаково
def _norm(name: str) -> str:
    """Приводит название породы к единому виду для поиска в словаре."""
    return re.sub(r"[-\s]+", " ", name.lower()).strip()


_RUSSIAN = {_norm(en): ru for en, ru in RUSSIAN_BREEDS.items()}


class DogBreedClassifier:
    """Классификатор породы (EfficientNetB3, 120 пород).

    В конструкторе загружает модель и список пород. Оба файла создаёт
    Colab-ноутбук notebooks/train_classifier.ipynb: модель -> models/,
    список пород -> data/.
    """

    def __init__(self):
        if not MODEL_PATH.exists() or not BREEDS_LIST_PATH.exists():
            raise RuntimeError(
                "Нет файлов классификатора: models/dog_breed_classifier_final.keras "
                "и data/breeds_list.txt (создаёт notebooks/train_classifier.ipynb)."
            )
        print("Загрузка классификатора:", MODEL_PATH)
        self.model = tf.keras.models.load_model(MODEL_PATH)
        with open(BREEDS_LIST_PATH, encoding="utf-8") as f:
            self.breeds = [line.strip() for line in f if line.strip()]
        self.use_tta = USE_TTA
        print(f"Классификатор готов: {len(self.breeds)} пород.")

    def breed_names(self, idx: int) -> tuple[str, str]:
        """Индекс выхода модели -> (название по-русски, по-английски)."""
        eng = self.breeds[idx]
        # в списке пород бывают имена папок датасета ("n02085620-Chihuahua",
        # "black-and-tan_coonhound") - приводим их к читаемому виду
        eng = re.sub(r"^n\d+-", "", eng).replace("_", " ").strip()
        eng = " ".join(w.capitalize() for w in eng.split())
        return _RUSSIAN.get(_norm(eng), eng), eng

    def _to_input(self, image: Image.Image) -> np.ndarray:
        """PIL-картинка -> тензор (1, 300, 300, 3), готовый для модели."""
        rgb = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        x = tf.keras.applications.efficientnet.preprocess_input(np.array(rgb))
        return x[None, ...]

    def predict(self, image: Image.Image, return_probs: bool = False) -> dict:
        """Определяет породу по фото собаки: топ-5 вариантов.

        return_probs=True добавляет в результат вектор вероятностей по всем
        120 породам ("probs") - его использует стабилизатор видео
        (app/stabilizer.py); в JSON-ответах API вектор не нужен.
        """
        probs = self.model.predict(self._to_input(image), verbose=0)[0]

        # TTA: усредняем с предсказанием для зеркальной копии. В Stanford Dogs
        # собаки сняты и слева, и справа, поэтому усреднение повышает точность
        # (~+1-2%) и делает вероятность стабильнее на видео
        if self.use_tta:
            flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
            probs = (probs + self.model.predict(self._to_input(flipped), verbose=0)[0]) / 2

        top = np.argsort(probs)[-5:][::-1]
        breeds = []
        for idx in top:
            ru, en = self.breed_names(idx)
            breeds.append({"breed_ru": ru, "breed_en": en, "confidence": float(probs[idx])})

        result = {
            "top_breed_ru": breeds[0]["breed_ru"],
            "top_breed_en": breeds[0]["breed_en"],
            "confidence": breeds[0]["confidence"],
            "other_predictions": breeds[1:],
        }
        if return_probs:
            result["probs"] = probs
        return result
