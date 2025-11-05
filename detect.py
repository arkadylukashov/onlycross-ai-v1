#!/usr/bin/env python3
"""
CLI утилита для определения обуви на изображении
"""
import argparse
import sys
import os
from modules.shoe_detector import ShoePredictor


def main():
    parser = argparse.ArgumentParser(
        description='Определение типа обуви на изображении',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  %(prog)s image.jpg
  %(prog)s /path/to/image.png
  %(prog)s image.jpg --type sneaker
  %(prog)s image.jpg --verbose
        """
    )
    
    parser.add_argument(
        'image',
        type=str,
        help='Путь к изображению'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='mobilenetv2',
        choices=['mobilenetv2', 'resnet50', 'inceptionv3'],
        help='Модель для использования (по умолчанию: mobilenetv2)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Показать все предсказания модели'
    )
    
    args = parser.parse_args()
    
    # Проверяем существование файла
    if not os.path.exists(args.image):
        print(f"❌ Ошибка: Файл '{args.image}' не найден", file=sys.stderr)
        sys.exit(1)
    
    # Проверяем расширение файла
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    if not args.image.lower().endswith(valid_extensions):
        print(f"⚠️  Предупреждение: Файл может не быть изображением", file=sys.stderr)
    
    try:
        # Создаем предиктор
        print(f"🔧 Загружаю модель {args.model}...")
        predictor = ShoePredictor(model_type=args.model)
        
        # Выполняем предсказание
        print(f"🔍 Анализирую {args.image}...")
        result = predictor.predict_from_path(args.image)
        
        if result is None:
            print("❌ Ошибка при обработке изображения", file=sys.stderr)
            sys.exit(1)
        
        # Выводим результат
        print("\n" + "=" * 60)
        print("📊 РЕЗУЛЬТАТ:")
        print("=" * 60)
        
        if result['is_shoe']:
            print(f"✓ Это обувь: ДА")
            print(f"Тип:          {result['type']}")
            print(f"Класс:        {result['class']}")
            print(f"Уверенность:  {result['confidence']:.2f}%")
        else:
            print(f"✗ Это обувь: НЕТ")
        
        if args.verbose and result.get('all_predictions'):
            print(f"\nВсе предсказания модели:")
            for pred in result['all_predictions']:
                marker = "→" if pred['class'] == result.get('class') else " "
                print(f"  {marker} {pred['class']:<30} {pred['confidence']:.2f}%")
        
        print("=" * 60)
        
        # Возвращаем код выхода
        sys.exit(0 if result['is_shoe'] else 1)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Прервано пользователем", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"❌ Ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()

