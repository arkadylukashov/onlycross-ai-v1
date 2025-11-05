# OnlyCross AI - Shoe Detection API

API для определения типа обуви на изображениях с использованием предобученных моделей ImageNet.

## Требования

- Python 3.8+
- pip

## Установка

### 1. Создание виртуального окружения

```bash
# Создание виртуального окружения
python3 -m venv venv

# Активация виртуального окружения
# На macOS/Linux:
source ./venv/bin/activate
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

## Запуск сервера

### Режим разработки (с автоперезагрузкой)

```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

### Продакшн режим

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Сервер будет доступен по адресу: `http://localhost:8000`

## API Документация

После запуска сервера доступны следующие эндпоинты:

- **GET** `http://localhost:8000/v1/` - Документация API в JSON формате
- **POST** `http://localhost:8000/v1/detect` - Определение обуви на изображении

## Примеры использования

### Получить документацию API

```bash
curl http://localhost:8000/v1/
```

### Определить обувь по base64 изображению

```bash
curl -X POST -H 'Content-Type: application/json' \
  -d '{"image_base64": "<base64_encoded_image>"}' \
  http://localhost:8000/v1/detect
```

### Определить обувь по URL изображения

```bash
curl -X POST -H 'Content-Type: application/json' \
  -d '{"image_url": "https://example.com/shoe.jpg"}' \
  http://localhost:8000/v1/detect
```

### Пример ответа (успех)

```json
{
  "status": true,
  "data": {
    "is_shoe": true,
    "type": "sneaker"
  }
}
```

### Пример ответа (ошибка)

```json
{
  "status": false,
  "data": {
    "code": 400,
    "message": "Provide either 'image_base64' or 'image_url' in JSON body"
  }
}
```

## Типы обуви

API определяет следующие типы обуви:

- `sneaker` - Кроссовки
- `boot` - Ботинки
- `sandal` - Сандалии
- `loafer` - Лоферы
- `heel` - Туфли на каблуке
- `slipper` - Тапочки и слипоны
- `oxford` - Классические туфли
- `cleat` - Футбольные бутсы
- `uggs` - UGGs
- `other` - Другое

## Структура проекта

```
v0/
├── modules/
│   └── shoe_detector/
│       ├── __init__.py
│       └── shoe_detector.py  # Модуль определения обуви
├── deprecated/               # Старые файлы (не используются)
├── server.py                 # FastAPI сервер
├── requirements.txt          # Зависимости
└── README.md                 # Этот файл
```

## CLI утилита

Для быстрой проверки изображений без запуска сервера можно использовать CLI утилиту:

### Базовое использование

```bash
python detect.py image.jpg
```

### С дополнительными опциями

```bash
# Показать все предсказания модели
python detect.py image.jpg --verbose

# Использовать другую модель (resnet50, inceptionv3)
python detect.py image.jpg --model resnet50

# Комбинация опций
python detect.py image.jpg --model inceptionv3 --verbose
```

### Пример вывода

```
🔧 Загружаю модель mobilenetv2...
✓ Модель mobilenetv2 загружена
🔍 Анализирую image.jpg...

============================================================
📊 РЕЗУЛЬТАТ:
============================================================
✓ Это обувь: ДА
Тип:          sneaker
Класс:        running_shoe
Уверенность:  85.23%
============================================================
```

**Преимущества CLI:**
- Быстрая проверка без запуска сервера
- Удобно для тестирования и отладки
- Меньше overhead (нет веб-сервера)

## Деактивация виртуального окружения

После завершения работы:

```bash
deactivate
```

## Примечания

- При первом запуске модель MobileNetV2 будет загружена автоматически (может занять некоторое время)
- Модель загружается один раз при старте сервера и используется для всех запросов
- Для обработки изображений используется предобученная модель ImageNet

