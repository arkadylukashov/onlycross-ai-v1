# shoe_predictor.py
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50, InceptionV3
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import os


class ShoePredictor:
    """Предиктор обуви на основе предобученных моделей ImageNet"""

    def __init__(self, model_type='mobilenetv2'):
        self.model_type = model_type
        self.model = None
        self.img_size = (224, 224)
        
        # Расширенный список ключевых слов для поиска
        self.shoe_keywords = [
            # Общие термины
            'shoe', 'sneaker', 'boot', 'sandal', 'loafer',
            'pump', 'heel', 'flip-flop', 'slipper', 'oxford',
            'wingtip', 'clog', 'wedge', 'brogue', 'moccasin',
            
            # Спортивная обувь
            'athletic shoe', 'running shoe', 'basketball shoe',
            'tennis shoe', 'soccer shoe', 'football shoe',
            'trainer', 'hightop', 'cleat', 'skate shoe',
            'hiking boot', 'cross trainer', 'walking shoe',
            # Футбольные бутсы
            'football boot', 'soccer boot', 'football cleat',
            'soccer cleat', 'studs', 'football studs',
            
            # Ботинки
            'combat boot', 'cowboy boot', 'ankle boot',
            'work boot', 'hiking boot', 'ski boot',
            'rain boot', 'rubber boot', 'wellington',
            
            # Туфли и каблуки
            'stiletto', 'pump', 'high heel', 'low heel',
            'kitten heel', 'block heel', 'mule', 'mary jane',
            'dress shoe',
            
            # Сандалии и открытая обувь
            'thong sandal', 'slide', 'espadrille',
            'birkenstock', 'flip flop', 'thong',
            
            # Зимняя и специальная обувь
            'ski boot', 'snow boot', 'winter boot',
            
            # Другие типы
            'canvas shoe', 'casual shoe', 'dress shoe',
            'court shoe', 'penny loafer', 'tassel loafer',
            'chukka boot', 'desert boot', 'chelsea boot',
            'dr martens', 'uggs', 'ugg', 'ugg boot',
            # Слипоны
            'slip-on', 'slip on', 'slipon'
        ]
        
        # Маппинг конкретных типов на обобщенные категории
        self.shoe_type_mapping = {
            # Кроссовки
            'sneaker': ['sneaker', 'athletic shoe', 'running shoe', 'basketball shoe',
                       'tennis shoe', 'trainer', 'hightop', 'skate shoe',
                       'cross trainer', 'walking shoe', 'canvas shoe', 'casual shoe'],
            
            # Футбольные бутсы
            'cleat': ['cleat', 'football boot', 'soccer boot', 'football cleat',
                     'soccer cleat', 'studs', 'football studs', 'soccer shoe',
                     'football shoe'],
            
            # Ботинки
            'boot': ['boot', 'combat boot', 'cowboy boot', 'ankle boot', 'work boot',
                    'hiking boot', 'ski boot', 'rain boot', 'rubber boot', 'wellington',
                    'chukka boot', 'desert boot', 'chelsea boot', 'dr martens',
                    'snow boot', 'winter boot'],
            
            # UGGs
            'uggs': ['uggs', 'ugg', 'ugg boot'],
            
            # Сандалии
            'sandal': ['sandal', 'thong sandal', 'slide', 'espadrille', 'birkenstock',
                      'flip flop', 'flip-flop', 'thong'],
            
            # Лоферы и мокасины
            'loafer': ['loafer', 'moccasin', 'penny loafer', 'tassel loafer'],
            
            # Туфли на каблуке
            'heel': ['pump', 'heel', 'stiletto', 'high heel', 'low heel', 'kitten heel',
                    'block heel', 'wedge', 'mary jane'],
            
            # Тапочки и слипоны
            'slipper': ['slipper', 'mule', 'slip-on', 'slip on', 'slipon'],
            
            # Классические туфли
            'oxford': ['oxford', 'wingtip', 'brogue', 'dress shoe', 'court shoe', 'clog']
        }
        
        self.load_model()
    
    def _get_shoe_type(self, class_name: str) -> str:
        """Определяет обобщенный тип обуви на основе класса"""
        if not class_name:
            return None
        
        # Нормализуем название класса (заменяем подчеркивания и дефисы на пробелы)
        class_name_normalized = class_name.lower().replace('_', ' ').replace('-', ' ')
        
        # Создаем список категорий с ключевыми словами, отсортированный по длине (сначала длинные, специфичные)
        categories_with_keywords = []
        for shoe_type, keywords in self.shoe_type_mapping.items():
            for keyword in keywords:
                # Сортируем по длине ключевого слова (длинные первыми для более точного совпадения)
                categories_with_keywords.append((len(keyword), shoe_type, keyword))
        
        # Сортируем по длине ключевого слова (по убыванию)
        categories_with_keywords.sort(reverse=True, key=lambda x: x[0])
        
        # Проверяем каждую категорию, начиная с самых специфичных
        for _, shoe_type, keyword in categories_with_keywords:
            keyword_normalized = keyword.lower().replace('-', ' ')
            # Проверяем вхождение ключевого слова
            if keyword_normalized in class_name_normalized:
                return shoe_type
        
        # Если не найдено, возвращаем общий тип
        return 'other'

    def load_model(self):
        """Загружает предобученную модель"""
        print(f"🔧 Загружаю модель {self.model_type}...")

        if self.model_type == 'mobilenetv2':
            self.model = MobileNetV2(weights='imagenet')
        elif self.model_type == 'resnet50':
            self.model = ResNet50(weights='imagenet')
        elif self.model_type == 'inceptionv3':
            self.model = InceptionV3(weights='imagenet')
        else:
            raise ValueError(f"Неизвестная модель: {self.model_type}")

        print(f"✓ Модель {self.model_type} загружена")

    def _prepare_image(self, img):
        """Подготавливает изображение для модели"""
        if isinstance(img, str):
            # Загружаем из файла
            img = keras_image.load_img(img, target_size=self.img_size)
        elif isinstance(img, Image.Image):
            # Если уже PIL Image
            img = img.resize(self.img_size)

        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        return img_array

    def predict_from_path(self, image_path):
        """Предсказание из файла"""
        try:
            img_array = self._prepare_image(image_path)
            predictions = self.model.predict(img_array, verbose=0)
            results = decode_predictions(predictions, top=5)[0]

            # Ищем обувь в результатах
            is_shoe = False
            shoe_confidence = 0.0
            shoe_class = None

            for class_id, class_name, confidence in results:
                class_name_lower = class_name.lower()

                # Проверяем ключевые слова
                for keyword in self.shoe_keywords:
                    if keyword in class_name_lower:
                        is_shoe = True
                        shoe_confidence = float(confidence * 100)
                        shoe_class = class_name
                        break

                if is_shoe:
                    break

            shoe_type = self._get_shoe_type(shoe_class) if is_shoe else None
            
            return {
                'is_shoe': is_shoe,
                'confidence': shoe_confidence,
                'class': shoe_class,
                'type': shoe_type,
                'all_predictions': [
                    {'class': name, 'confidence': float(conf * 100)}
                    for _, name, conf in results
                ]
            }

        except Exception as e:
            print(f"❌ Ошибка при обработке {image_path}: {e}")
            return None

    def predict_from_base64(self, base64_string):
        """Предсказание из base64"""
        try:
            img_data = base64.b64decode(base64_string)
            img = Image.open(BytesIO(img_data))

            # Конвертируем RGBA в RGB если нужно
            if img.mode == 'RGBA':
                img = img.convert('RGB')

            img_array = self._prepare_image(img)
            predictions = self.model.predict(img_array, verbose=0)
            results = decode_predictions(predictions, top=5)[0]

            # Ищем обувь в результатах
            is_shoe = False
            shoe_confidence = 0.0
            shoe_class = None

            for class_id, class_name, confidence in results:
                class_name_lower = class_name.lower()

                # Проверяем ключевые слова
                for keyword in self.shoe_keywords:
                    if keyword in class_name_lower:
                        is_shoe = True
                        shoe_confidence = float(confidence * 100)
                        shoe_class = class_name
                        break

                if is_shoe:
                    break

            shoe_type = self._get_shoe_type(shoe_class) if is_shoe else None
            
            return {
                'is_shoe': is_shoe,
                'confidence': shoe_confidence,
                'class': shoe_class,
                'type': shoe_type,
                'all_predictions': [
                    {'class': name, 'confidence': float(conf * 100)}
                    for _, name, conf in results
                ]
            }

        except Exception as e:
            print(f"❌ Ошибка при обработке base64: {e}")
            return None

    def predict_from_folder(self, folder_path):
        """Предсказание для всех картинок в папке"""
        results = []

        for filename in os.listdir(folder_path):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                file_path = os.path.join(folder_path, filename)
                result = self.predict_from_path(file_path)

                if result:
                    results.append({
                        'file': filename,
                        **result
                    })

        return results


# ============ ТЕСТИРОВАНИЕ ============
if __name__ == '__main__':
    print("=" * 60)
    print("   ДЕТЕКТОР ОБУВИ (PRETRAINED)")
    print("=" * 60)

    # Создаем предиктор
    predictor = ShoePredictor(model_type='mobilenetv2')

    print("\n📋 Доступные модели:")
    print("   - mobilenetv2 (быстрая, 224x224)")
    print("   - resnet50 (точнее, 224x224)")
    print("   - inceptionv3 (очень точная, 299x299)")

    # ВАРИАНТ 1: Предсказание из файла
    print("\n[ВАРИАНТ 1] Предсказание из файла")
    test_image = 'test_shoe.jpg'  # Замени на свою картинку

    if os.path.exists(test_image):
        print(f"\n🔍 Анализирую {test_image}...")
        result = predictor.predict_from_path(test_image)

        if result:
            print("\n" + "=" * 60)
            print("📊 РЕЗУЛЬТАТ:")
            print("=" * 60)
            print(f"Это обувь?:        {'ДА ✓' if result['is_shoe'] else 'НЕТ ✗'}")
            if result['is_shoe']:
                print(f"Класс:             {result['class']}")
                print(f"Уверенность:       {result['confidence']:.2f}%")
            print(f"\nВсе предсказания:")
            for pred in result['all_predictions']:
                print(f"   - {pred['class']}: {pred['confidence']:.2f}%")
            print("=" * 60)
    else:
        print(f"❌ Файл {test_image} не найден")
        print("Создай test_shoe.jpg в папке проекта")

    # ВАРИАНТ 2: Предсказание из папки
    print("\n[ВАРИАНТ 2] Предсказание для папки с фото")
    test_folder = 'test_images'

    if os.path.exists(test_folder):
        print(f"\n🔍 Анализирую картинки в {test_folder}...")
        results = predictor.predict_from_folder(test_folder)

        if results:
            print("\n" + "=" * 60)
            print("📊 РЕЗУЛЬТАТЫ:")
            print("=" * 60)

            shoes_found = 0
            for res in results:
                status = '✓ ОБУВЬ' if res['is_shoe'] else '✗ НЕ ОБУВЬ'
                print(f"{res['file']:<30} {status:<15} {res['confidence']:.2f}%")
                if res['is_shoe']:
                    shoes_found += 1

            print("=" * 60)
            print(f"Всего обуви найдено: {shoes_found}/{len(results)}")
            print("=" * 60)
    else:
        print(f"❌ Папка {test_folder} не найдена")
        print("Создай папку test_images с картинками")

    # ВАРИАНТ 3: Предсказание из base64
    print("\n[ВАРИАНТ 3] Пример с base64")
    if os.path.exists(test_image):
        with open(test_image, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()

        result = predictor.predict_from_base64(b64)
        print(f"Результат из base64: {'ОБУВЬ ✓' if result['is_shoe'] else 'НЕ ОБУВЬ ✗'}")

