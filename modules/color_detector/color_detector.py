"""
Модуль для определения цветов обуви на изображении
"""
import numpy as np
from PIL import Image
import base64
from io import BytesIO
from typing import List, Dict, Tuple, Optional
import cv2


class ColorDetector:
    """Детектор цветов обуви на изображении"""

    def __init__(self, use_segmentation: bool = True):
        """
        Args:
            use_segmentation: Если True, сначала выделяет область обуви перед анализом цветов
        """
        self.use_segmentation = use_segmentation
        self.segmenter = None
        
        if self.use_segmentation:
            try:
                from modules.shoe_segmenter import ShoeSegmenter
                self.segmenter = ShoeSegmenter()
            except Exception as e:
                print(f"⚠️ Не удалось загрузить сегментатор: {e}")
                print("⚠️ Буду анализировать цвета всего изображения")
                self.use_segmentation = False
        # Маппинг RGB цветов в названия (только указанные цвета)
        self.color_names = {
            # Белый
            'white': [(255, 255, 255), (250, 250, 250), (245, 245, 245), (240, 240, 240), (250, 249, 246), (253, 245, 230)],
            
            # Серый
            'gray': [(128, 128, 128), (169, 169, 169), (105, 105, 105), (192, 192, 192), (54, 69, 79), (47, 79, 79), (100, 100, 100), (150, 150, 150)],
            'grey': [(128, 128, 128), (169, 169, 169), (105, 105, 105), (192, 192, 192)],  # Альтернативное написание
            
            # Черный
            'black': [(0, 0, 0), (10, 10, 10), (20, 20, 20), (30, 30, 30), (40, 40, 40), (50, 50, 50)],
            
            # Зеленый
            'green': [(0, 128, 0), (0, 255, 0), (34, 139, 34), (50, 205, 50), (0, 200, 0), (0, 150, 0), (46, 125, 50)],
            
            # Синий
            'blue': [(0, 0, 255), (0, 0, 200), (0, 0, 139), (25, 25, 112), (0, 0, 180), (0, 0, 160), (0, 0, 220)],
            'navy': [(0, 0, 128), (0, 0, 102), (25, 25, 112)],  # Темно-синий -> синий
            
            # Голубой
            'sky_blue': [(135, 206, 235), (135, 206, 250), (173, 216, 230), (176, 224, 230), (0, 191, 255)],
            'cyan': [(0, 255, 255), (0, 206, 209), (64, 224, 208), (72, 209, 204)],  # Голубой
            
            # Фиолетовый
            'purple': [(128, 0, 128), (138, 43, 226), (148, 0, 211), (75, 0, 130), (147, 112, 219)],
            'violet': [(238, 130, 238), (138, 43, 226), (148, 0, 211)],  # Фиолетовый
            
            # Розовый
            'pink': [(255, 192, 203), (255, 182, 193), (255, 105, 180), (255, 20, 147), (255, 160, 122), (255, 192, 203)],
            
            # Красный
            'red': [(255, 0, 0), (200, 0, 0), (180, 0, 0), (220, 20, 20), (139, 0, 0), (128, 0, 0), (220, 20, 60), (255, 69, 0)],
            'burgundy': [(128, 0, 32), (120, 0, 30), (100, 0, 25)],  # Бордовый -> красный
            'maroon': [(128, 0, 0), (115, 0, 0), (100, 0, 0)],  # Темно-красный -> красный
            
            # Оранжевый
            'orange': [(255, 165, 0), (255, 140, 0), (255, 127, 0), (255, 99, 71), (255, 69, 0)],
            'coral': [(255, 127, 80), (255, 114, 86)],  # Коралловый -> оранжевый
            
            # Желтый
            'yellow': [(255, 255, 0), (255, 215, 0), (255, 255, 51), (255, 255, 100), (255, 255, 150), (255, 255, 200)],
            
            # Золотой
            'gold': [(255, 215, 0), (218, 165, 32), (184, 134, 11), (255, 223, 0), (212, 175, 55)],
            
            # Бежевый
            'beige': [(245, 245, 220), (250, 240, 230), (245, 222, 179), (255, 228, 196), (238, 203, 173)],
            'cream': [(255, 253, 208), (255, 255, 240), (255, 250, 205)],  # Кремовый -> бежевый
            'tan': [(210, 180, 140), (222, 184, 135)],  # Загорелый -> бежевый
            'camel': [(193, 154, 107), (184, 134, 11)],  # Верблюжий -> бежевый
            
            # Коричневый
            'brown': [(139, 69, 19), (160, 82, 45), (101, 67, 33), (85, 107, 47), (165, 42, 42), (128, 0, 0), (101, 67, 33)],
            'chocolate': [(123, 63, 0), (139, 69, 19), (210, 105, 30)],  # Шоколадный -> коричневый
        }

    def _rgb_to_color_name(self, r: int, g: int, b: int) -> str:
        """Преобразует RGB в название цвета (только из указанного списка)"""
        min_distance = float('inf')
        color_name = 'unknown'
        
        # Маппинг альтернативных названий на основные цвета из списка
        # Финальный список: white, gray, black, green, blue, sky_blue (голубой), 
        # purple (фиолетовый), pink (розовый), red (красный), orange (оранжевый), 
        # yellow (желтый), gold (золотой), beige (бежевый), brown (коричневый)
        color_mapping = {
            'grey': 'gray',  # Альтернативное написание серого
            'navy': 'blue',  # Темно-синий -> синий
            'cyan': 'sky_blue',  # Голубой/циан -> голубой
            'teal': 'blue',  # Бирюзовый -> синий
            'violet': 'purple',  # Фиолетовый
            'lavender': 'purple',  # Лавандовый -> фиолетовый
            'burgundy': 'red',  # Бордовый -> красный
            'maroon': 'red',  # Темно-красный -> красный
            'coral': 'orange',  # Коралловый -> оранжевый
            'cream': 'beige',  # Кремовый -> бежевый
            'tan': 'beige',  # Загорелый -> бежевый
            'camel': 'beige',  # Верблюжий -> бежевый
            'chocolate': 'brown',  # Шоколадный -> коричневый
            'silver': 'gray',  # Серебряный -> серый
            'charcoal': 'gray',  # Угольный -> серый
        }
        
        for name, color_list in self.color_names.items():
            for color in color_list:
                # Вычисляем евклидово расстояние
                distance = np.sqrt((r - color[0])**2 + (g - color[1])**2 + (b - color[2])**2)
                if distance < min_distance:
                    min_distance = distance
                    color_name = name
        
        # Применяем маппинг альтернативных названий
        if color_name in color_mapping:
            color_name = color_mapping[color_name]
        
        # Если цвет очень близок к белому/черному/серому, возвращаем более точное название
        if min_distance > 50:  # Если расстояние большое, возможно это смешанный цвет
            # Проверяем яркость
            brightness = (r + g + b) / 3
            saturation = max(r, g, b) - min(r, g, b)  # Простая оценка насыщенности
            
            if brightness < 30:
                return 'black'
            elif brightness > 230 and saturation < 30:
                return 'white'
            elif 100 < brightness < 180 and saturation < 50:
                return 'gray'
        
        return color_name

    def _extract_dominant_colors(self, image: Image.Image, k: int = 5, use_hsv: bool = True) -> List[Tuple[int, int, int, float]]:
        """
        Извлекает доминирующие цвета из изображения используя K-means
        Использует HSV цветовое пространство для лучшего разделения цветов
        АГРЕССИВНО фильтрует фон (черные/белые пиксели)
        """
        try:
            # Конвертируем PIL Image в numpy array (PIL использует RGB)
            img_array = np.array(image)
            
            # Преобразуем в RGB формат если нужно
            if len(img_array.shape) == 3:
                if img_array.shape[2] == 4:  # RGBA
                    img_array = img_array[:, :, :3]
                elif img_array.shape[2] == 3:
                    pass  # Уже RGB
            
            # КРИТИЧЕСКИ ВАЖНО: Фильтруем черные пиксели ПЕРЕД кластеризацией
            # Это гарантирует, что мы анализируем только цвета объекта, а не фона
            brightness = np.mean(img_array, axis=2) if len(img_array.shape) == 3 else img_array
            
            # Вычисляем статистику для адаптивной фильтрации
            mean_brightness = np.mean(brightness)
            std_brightness = np.std(brightness)
            
            # Создаем маску для пикселей объекта (не фон)
            # Адаптивно определяем порог в зависимости от распределения яркости
            if mean_brightness < 50:
                # Темный фон - исключаем очень темные пиксели
                threshold = max(30, mean_brightness + std_brightness * 0.5)
                object_mask = brightness > threshold
            elif mean_brightness > 220:
                # Светлый фон - исключаем очень светлые пиксели (но оставляем светлые объекты)
                # Но если это сегментированное изображение, возможно белый - это объект
                # Используем более мягкий фильтр
                threshold = min(245, mean_brightness - std_brightness * 0.3)
                object_mask = brightness < threshold
            else:
                # Нормальный фон - исключаем очень темные (черный фон)
                threshold = max(25, mean_brightness - std_brightness)
                object_mask = brightness > threshold
            
            # Применяем маску к изображению
            # Создаем маску для всех каналов
            if len(img_array.shape) == 3:
                mask_3d = np.stack([object_mask] * 3, axis=2)
                masked_img = img_array.copy()
                masked_img[~mask_3d] = 0  # Зануляем фоновые пиксели
            else:
                masked_img = img_array
            
            # Проверяем, сколько пикселей осталось
            valid_pixels_count = np.sum(object_mask)
            if valid_pixels_count < 100:
                # Если слишком мало, ослабляем фильтр
                object_mask = brightness > 15
                if len(img_array.shape) == 3:
                    mask_3d = np.stack([object_mask] * 3, axis=2)
                    masked_img = img_array.copy()
                    masked_img[~mask_3d] = 0
            
            # Конвертируем RGB в BGR для OpenCV
            img_bgr = cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR)
            
            if use_hsv:
                # Конвертируем в HSV для лучшего разделения цветов
                img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                pixels = img_hsv.reshape(-1, 3)
            else:
                # Альтернатива: Lab цветовое пространство
                img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
                pixels = img_lab.reshape(-1, 3)
            
            # Фильтруем пиксели, которые были занулены (фон)
            if len(img_array.shape) == 3:
                # Создаем маску для пикселей (плоская версия)
                object_mask_flat = object_mask.reshape(-1)
                # Берем только пиксели объекта
                pixels = pixels[object_mask_flat]
            
            if len(pixels) < k:
                # Если пикселей меньше, чем кластеров, используем средний цвет
                if len(pixels) > 0:
                    avg_color_hsv = np.mean(pixels, axis=0)
                    avg_color_hsv_uint8 = avg_color_hsv.astype(np.uint8).reshape(1, 1, 3)
                    avg_color_bgr = cv2.cvtColor(avg_color_hsv_uint8, cv2.COLOR_HSV2BGR) if use_hsv else cv2.cvtColor(avg_color_hsv_uint8, cv2.COLOR_LAB2BGR)
                    avg_color_rgb = cv2.cvtColor(avg_color_bgr, cv2.COLOR_BGR2RGB)
                    r, g, b = avg_color_rgb[0, 0]
                    return [(int(r), int(g), int(b), 100.0)]
                else:
                    # Если совсем нет пикселей, возвращаем средний цвет всего изображения
                    avg_color = np.mean(img_array.reshape(-1, 3), axis=0)
                    return [(int(avg_color[0]), int(avg_color[1]), int(avg_color[2]), 100.0)]
            
            pixels = np.float32(pixels)
            
            # Применяем K-means кластеризацию
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            flags = cv2.KMEANS_RANDOM_CENTERS
            
            _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, flags)
            
            # Подсчитываем количество пикселей в каждом кластере
            unique_labels, counts = np.unique(labels, return_counts=True)
            
            # Конвертируем центры кластеров обратно в RGB
            color_percentages = []
            for i in range(len(unique_labels)):
                center = centers[i].astype(np.uint8).reshape(1, 1, 3)
                
                if use_hsv:
                    # Конвертируем HSV -> BGR -> RGB
                    center_bgr = cv2.cvtColor(center, cv2.COLOR_HSV2BGR)
                else:
                    # Конвертируем Lab -> BGR -> RGB
                    center_bgr = cv2.cvtColor(center, cv2.COLOR_LAB2BGR)
                
                center_rgb = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2RGB)
                r, g, b = center_rgb[0, 0]
                
                percentage = (counts[i] / len(labels)) * 100
                color_percentages.append((int(r), int(g), int(b), percentage))
            
            # Сортируем по проценту (от большего к меньшему)
            color_percentages.sort(key=lambda x: x[3], reverse=True)
            
            return color_percentages
            
        except Exception as e:
            print(f"⚠️ Ошибка при извлечении цветов: {e}")
            # Fallback: простое среднее значение
            img_array = np.array(image)
            if len(img_array.shape) == 3:
                if img_array.shape[2] == 4:
                    img_array = img_array[:, :, :3]
                avg_color = np.mean(img_array.reshape(-1, 3), axis=0)
                return [(int(avg_color[0]), int(avg_color[1]), int(avg_color[2]), 100.0)]
            return [(128, 128, 128, 100.0)]

    def detect_colors_from_image(self, image: Image.Image, max_colors: int = 3) -> Dict:
        """Определяет цвета на изображении (только обуви, если используется сегментация)"""
        try:
            # Если используется сегментация, сначала выделяем область обуви
            if self.use_segmentation and self.segmenter:
                segmented_image = self.segmenter.segment_shoe(image)
                if segmented_image and segmented_image.size[0] > 0 and segmented_image.size[1] > 0:
                    # Используем выделенную область для анализа цветов
                    image = segmented_image
                else:
                    # Если сегментация не удалась, используем исходное изображение
                    print("⚠️ Сегментация не удалась, анализирую все изображение")
            
            # Извлекаем доминирующие цвета используя HSV цветовое пространство
            # HSV лучше разделяет цвета, учитывая восприятие человеком
            dominant_colors = self._extract_dominant_colors(image, k=max_colors + 2, use_hsv=True)
            
            # Фильтруем слишком похожие цвета и черный/белый фоны
            filtered_colors = []
            seen_colors = set()
            
            for r, g, b, percentage in dominant_colors:
                brightness = (r + g + b) / 3
                saturation = max(r, g, b) - min(r, g, b)  # Простая оценка насыщенности
                
                # АГРЕССИВНО фильтруем фон
                # Пропускаем очень темные цвета (черный фон)
                if brightness < 30:
                    continue
                
                # Пропускаем очень светлые ненасыщенные цвета (белый/серый фон)
                # Но только если они не занимают большую часть (тогда это может быть белая обувь)
                if brightness > 240 and saturation < 15 and percentage < 50:
                    continue
                
                # Пропускаем очень темные ненасыщенные цвета (черный/серый фон)
                if brightness < 60 and saturation < 20:
                    continue
                
                # Проверяем, не слишком ли похож на уже добавленные цвета
                is_similar = False
                for seen_r, seen_g, seen_b in seen_colors:
                    distance = np.sqrt((r - seen_r)**2 + (g - seen_g)**2 + (b - seen_b)**2)
                    if distance < 30:  # Порог похожести
                        is_similar = True
                        break
                
                if not is_similar:
                    color_name = self._rgb_to_color_name(r, g, b)
                    filtered_colors.append({
                        'name': color_name,
                        'rgb': [r, g, b],
                        'percentage': round(percentage, 2)
                    })
                    seen_colors.add((r, g, b))
                    
                    if len(filtered_colors) >= max_colors:
                        break
            
            # Если не нашли достаточно цветов, добавляем хотя бы один
            if not filtered_colors and dominant_colors:
                r, g, b, p = dominant_colors[0]
                color_name = self._rgb_to_color_name(r, g, b)
                filtered_colors.append({
                    'name': color_name,
                    'rgb': [r, g, b],
                    'percentage': round(p, 2)
                })
            
            # Определяем основной цвет
            primary_color = filtered_colors[0]['name'] if filtered_colors else 'unknown'
            
            return {
                'primary': primary_color,
                'colors': filtered_colors
            }
            
        except Exception as e:
            print(f"❌ Ошибка при определении цветов: {e}")
            return {
                'primary': 'unknown',
                'colors': []
            }

    def detect_colors_from_base64(self, base64_string: str, max_colors: int = 3) -> Dict:
        """Определяет цвета из base64 изображения"""
        try:
            img_data = base64.b64decode(base64_string)
            img = Image.open(BytesIO(img_data))
            
            # Конвертируем RGBA в RGB если нужно
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            
            return self.detect_colors_from_image(img, max_colors)
            
        except Exception as e:
            print(f"❌ Ошибка при обработке base64: {e}")
            return {
                'primary': 'unknown',
                'colors': []
            }

    def detect_colors_from_path(self, image_path: str, max_colors: int = 3) -> Dict:
        """Определяет цвета из файла изображения"""
        try:
            img = Image.open(image_path)
            
            # Конвертируем RGBA в RGB если нужно
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            
            return self.detect_colors_from_image(img, max_colors)
            
        except Exception as e:
            print(f"❌ Ошибка при обработке {image_path}: {e}")
            return {
                'primary': 'unknown',
                'colors': []
            }

