"""
Модуль для выделения области обуви на изображении
Использует YOLO для детекции обуви с bounding box
"""
import numpy as np
from PIL import Image
import cv2
from typing import Optional, Tuple
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️ ultralytics не установлен, YOLO недоступен")


class ShoeSegmenter:
    """Сегментатор обуви на изображении используя YOLO"""

    def __init__(self):
        self.yolo_model = None
        if YOLO_AVAILABLE:
            try:
                # Загружаем YOLOv8 (предобученная модель на COCO dataset)
                # COCO содержит классы: класс 52 - "shoe", класс 53 - "sneaker"
                print("🔧 Загружаю YOLO модель для детекции обуви...")
                self.yolo_model = YOLO('yolov8n.pt')  # nano - быстрая модель
                print("✓ YOLO модель загружена")
            except Exception as e:
                print(f"⚠️ Не удалось загрузить YOLO модель: {e}")
                print("⚠️ Будет использован fallback метод выделения области")
                self.yolo_model = None

    def _detect_shoe_with_yolo(self, image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        """
        Использует YOLO для детекции обуви
        Возвращает bounding box (x1, y1, x2, y2) или None
        """
        if self.yolo_model is None:
            return None
        
        try:
            # YOLO работает с numpy массивами или путями
            # Конвертируем PIL Image в numpy
            img_array = np.array(image)
            
            # YOLO ожидает RGB
            if len(img_array.shape) == 3:
                if img_array.shape[2] == 4:  # RGBA
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            
            # Запускаем детекцию с более строгими параметрами
            # conf - минимальная уверенность для детекции
            results = self.yolo_model(img_array, conf=0.4, verbose=False)
            
            # В COCO dataset нет класса "shoe", но YOLO может детектировать другие объекты
            # Используем стратегию: находим самую большую детекцию с высокой уверенностью
            # Это обычно будет основной объект на изображении (скорее всего обувь)
            
            height, width = img_array.shape[:2]
            total_area = height * width
            
            all_detections = []
            
            # Собираем все детекции
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    if confidence > 0.35:  # Повышенный порог уверенности
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        area = (x2 - x1) * (y2 - y1)
                        area_percent = (area / total_area) * 100
                        
                        # Предпочитаем детекции, которые занимают значительную часть изображения
                        # (10-80% от общей площади) - это обычно объект, а не фон
                        if 5 < area_percent < 85:  # Не слишком маленькие и не слишком большие
                            all_detections.append({
                                'bbox': (x1, y1, x2, y2),
                                'confidence': confidence,
                                'area': area,
                                'area_percent': area_percent,
                                'class_id': class_id
                            })
            
            if not all_detections:
                return None
            
            # Сортируем по комбинации площади и уверенности
            # Предпочитаем большие объекты с высокой уверенностью
            all_detections.sort(key=lambda x: x['area'] * x['confidence'], reverse=True)
            
            # Берем лучшую детекцию
            best_detection = all_detections[0]
            
            # Проверяем, что детекция достаточно большая и уверенная
            if best_detection['area'] > 1500 and best_detection['confidence'] > 0.35:
                return best_detection['bbox']
            
            # Если не подходит, пробуем следующую
            if len(all_detections) > 1:
                second_best = all_detections[1]
                if second_best['area'] > 1500 and second_best['confidence'] > 0.35:
                    return second_best['bbox']
            
            # Если ничего не подходит, возвращаем самую большую
            return all_detections[0]['bbox']
            
        except Exception as e:
            print(f"⚠️ Ошибка при детекции YOLO: {e}")
            return None

    def _remove_background_from_crop(self, cropped_img: np.ndarray) -> np.ndarray:
        """
        Дополнительно фильтрует фон в обрезанном изображении
        Использует градиенты и анализ яркости для выделения объекта
        """
        try:
            # Конвертируем в grayscale для анализа
            gray = cv2.cvtColor(cropped_img, cv2.COLOR_RGB2GRAY)
            
            # Вычисляем статистику яркости
            mean_brightness = np.mean(gray)
            std_brightness = np.std(gray)
            
            # Если изображение очень темное или очень светлое, используем другой подход
            if mean_brightness < 50:  # Темный фон
                # Используем threshold для выделения светлых объектов
                _, mask = cv2.threshold(gray, mean_brightness + std_brightness, 255, cv2.THRESH_BINARY)
            elif mean_brightness > 200:  # Светлый фон
                # Используем threshold для выделения темных объектов
                _, mask = cv2.threshold(gray, mean_brightness - std_brightness, 255, cv2.THRESH_BINARY_INV)
            else:
                # Используем адаптивный threshold
                mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                            cv2.THRESH_BINARY, 11, 2)
            
            # Морфологические операции для очистки
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Находим наибольший контур (предположительно объект)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Находим самый большой контур
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Создаем маску для самого большого контура
                object_mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.drawContours(object_mask, [largest_contour], -1, 255, -1)
                
                # Применяем маску к изображению
                mask_3d = cv2.merge([object_mask, object_mask, object_mask])
                filtered = cv2.bitwise_and(cropped_img, mask_3d)
                
                # Находим bounding box объекта в маске
                coords = cv2.findNonZero(object_mask)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)
                    # Обрезаем еще раз, чтобы убрать черные области
                    filtered = filtered[y:y+h, x:x+w]
                    
                    if filtered.shape[0] > 30 and filtered.shape[1] > 30:
                        return filtered
            
            # Если не получилось, возвращаем исходное обрезанное изображение
            return cropped_img
            
        except Exception as e:
            print(f"⚠️ Ошибка при фильтрации фона: {e}")
            return cropped_img

    def _detect_shoe_region_simple(self, image: np.ndarray) -> np.ndarray:
        """Fallback метод: использует анализ изображения для выделения области объекта"""
        height, width = image.shape[:2]
        
        # Конвертируем в grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Применяем Gaussian blur для уменьшения шума
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Вычисляем статистику яркости для определения порога
        mean_brightness = np.mean(blurred)
        median_brightness = np.median(blurred)
        std_brightness = np.std(blurred)
        
        # Для светлых объектов на темном фоне используем порог выше медианы
        # Это более надежно, чем среднее, так как медиана меньше подвержена выбросам
        threshold_value = max(median_brightness + std_brightness, mean_brightness + 20)
        threshold_value = min(threshold_value, 200)  # Не делаем порог слишком высоким
        
        # Метод 1: Улучшенный threshold для светлых объектов
        _, thresh1 = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)
        
        # Метод 2: Адаптивный threshold с большим блоком для светлых объектов
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 15, 5  # Увеличен размер блока для лучшей обработки
        )
        
        # Метод 3: Otsu с инверсией для темных фонов
        # Если большая часть изображения темная, Otsu может работать лучше с инверсией
        _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Если средняя яркость очень низкая (темный фон), инвертируем Otsu результат
        if mean_brightness < 80:
            # Темный фон - используем инвертированный Otsu
            _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            otsu_thresh = cv2.bitwise_not(otsu_thresh)
        
        # Объединяем результаты разных методов
        combined = cv2.bitwise_or(thresh1, adaptive_thresh)
        combined = cv2.bitwise_or(combined, otsu_thresh)
        
        # Морфологические операции для удаления шума и заполнения пробелов
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((5, 5), np.uint8)
        kernel_large = np.ones((7, 7), np.uint8)
        
        # Удаляем мелкий шум
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_small, iterations=1)
        # Заполняем пробелы внутри объектов
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_medium, iterations=3)
        # Удаляем большие артефакты
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_medium, iterations=1)
        
        # Также используем edge detection для более точного определения границ
        edges = cv2.Canny(blurred, 30, 100)  # Более чувствительные пороги
        
        # Утолщаем края
        edges = cv2.dilate(edges, kernel_small, iterations=1)
        
        # Объединяем edge detection с threshold
        final_mask = cv2.bitwise_or(cleaned, edges)
        
        # Финальная очистка
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
        
        # Находим контуры
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Фильтруем контуры по размеру (убираем слишком маленькие)
            min_area = (width * height) * 0.02  # Минимум 2% от размера изображения
            large_contours = [c for c in contours if cv2.contourArea(c) > min_area]
            
            if large_contours:
                # Сортируем контуры по площади
                large_contours.sort(key=cv2.contourArea, reverse=True)
                
                # Создаем маску с точными контурами (не только bounding box!)
                mask = np.zeros((height, width), dtype=np.uint8)
                
                # Заполняем все большие контуры
                for contour in large_contours[:5]:  # Берем до 5 самых больших
                    cv2.drawContours(mask, [contour], -1, 255, -1)
                
                # Находим общий bounding box для всех контуров
                all_x = []
                all_y = []
                all_x2 = []
                all_y2 = []
                
                for contour in large_contours[:5]:
                    x, y, w, h = cv2.boundingRect(contour)
                    all_x.append(x)
                    all_y.append(y)
                    all_x2.append(x + w)
                    all_y2.append(y + h)
                
                if all_x:  # Проверяем, что есть контуры
                    x1 = max(0, min(all_x) - 15)
                    y1 = max(0, min(all_y) - 15)
                    x2 = min(width, max(all_x2) + 15)
                    y2 = min(height, max(all_y2) + 15)
                    
                    # Обрезаем маску до bounding box, но сохраняем точную форму
                    mask_cropped = mask[y1:y2, x1:x2]
                    final_mask = np.zeros((height, width), dtype=np.uint8)
                    final_mask[y1:y2, x1:x2] = mask_cropped
                    
                    return final_mask
            else:
                # Если контуры слишком маленькие, используем центральную область
                margin = 0.15
                x1 = int(width * margin)
                y1 = int(height * margin)
                x2 = int(width * (1 - margin))
                y2 = int(height * (1 - margin))
        else:
            # Если контуры не найдены, используем центральную область
            margin = 0.15
            x1 = int(width * margin)
            y1 = int(height * margin)
            x2 = int(width * (1 - margin))
            y2 = int(height * (1 - margin))
        
        # Создаем маску
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 255
        
        return mask

    def segment_shoe(self, image: Image.Image) -> Optional[Image.Image]:
        """
        Выделяет область обуви на изображении используя YOLO bounding box
        Возвращает обрезанное изображение только с обувью
        """
        try:
            # Конвертируем PIL Image в numpy array
            img_array = np.array(image)
            
            # Конвертируем RGBA в RGB если нужно
            if len(img_array.shape) == 3 and img_array.shape[2] == 4:
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            elif len(img_array.shape) == 3:
                img_rgb = img_array
            else:
                return None
            
            # Пробуем использовать YOLO для детекции обуви
            bbox = self._detect_shoe_with_yolo(image)
            
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                
                # Добавляем небольшой отступ для включения краев
                padding = 5  # Уменьшаем отступ, чтобы меньше фона
                height, width = img_rgb.shape[:2]
                
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(width, x2 + padding)
                y2 = min(height, y2 + padding)
                
                # Обрезаем изображение по bounding box
                cropped = img_rgb[y1:y2, x1:x2]
                
                # Проверяем, что область не слишком маленькая
                if cropped.shape[0] > 50 and cropped.shape[1] > 50:
                    # Дополнительно фильтруем фон в обрезанном изображении
                    # Используем edge detection и градиенты для выделения объекта
                    cropped_filtered = self._remove_background_from_crop(cropped)
                    
                    # Конвертируем обратно в PIL Image
                    segmented_pil = Image.fromarray(cropped_filtered)
                    return segmented_pil
            
            # Если YOLO не сработал, используем fallback метод
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            mask = self._detect_shoe_region_simple(img_bgr)
            
            # Применяем маску к изображению
            mask_3d = cv2.merge([mask, mask, mask])
            masked_image = cv2.bitwise_and(img_rgb, mask_3d)
            
            # Находим область, где маска не равна нулю
            coords = cv2.findNonZero(mask)
            if coords is not None and len(coords) > 100:
                x, y, w, h = cv2.boundingRect(coords)
                
                if w > 50 and h > 50:
                    # Обрезаем изображение до области обуви
                    cropped = masked_image[y:y+h, x:x+w]
                    
                    cropped_mask = mask[y:y+h, x:x+w]
                    cropped_mask_3d = cv2.merge([cropped_mask, cropped_mask, cropped_mask])
                    final_cropped = cv2.bitwise_and(cropped, cropped_mask_3d)
                    
                    segmented_pil = Image.fromarray(final_cropped)
                    
                    if segmented_pil.size[0] > 0 and segmented_pil.size[1] > 0:
                        return segmented_pil
            
            # Если не удалось найти область, возвращаем исходное изображение
            print("⚠️ Сегментация не смогла выделить объект, используем все изображение")
            return image
            
        except Exception as e:
            print(f"❌ Ошибка при сегментации обуви: {e}")
            return image

