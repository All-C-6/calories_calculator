import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CaloriesPredictionDataset(Dataset):
    """
    Датасет для предсказания калорийности блюд на основе изображения и текстового описания ингредиентов.
    """

    def __init__(
        self,
        dish_dataframe_path: str,
        ingredients_dataframe_path: str,
        images_directory_path: str,
        split: str = 'train',
        image_transform: Optional[transforms.Compose] = None,
        maximum_ingredient_name_length: int = 512
    ):
        """
        Args:
            dish_dataframe_path: путь к data/dish.csv
            ingredients_dataframe_path: путь к data/ingredients.csv
            images_directory_path: путь к data/images
            split: 'train', 'val' или 'test'
            image_transform: трансформации для изображений
            maximum_ingredient_name_length: максимальная длина текста ингредиентов
        """
        self.images_directory_path = Path(images_directory_path)
        self.maximum_ingredient_name_length = maximum_ingredient_name_length
        self.split = split

        # Загрузка данных
        self.dish_dataframe = pd.read_csv(dish_dataframe_path)

        # Фильтрация по split
        # Если в CSV есть колонка split, используем её
        # Иначе делим вручную: train 70%, val 15%, test 15%
        if 'split' in self.dish_dataframe.columns:
            # Маппинг: если в данных 'train'/'test', то val берем из test
            if split == 'train':
                self.dish_dataframe = self.dish_dataframe[self.dish_dataframe['split'] == 'train']
            elif split == 'val':
                # Берем первую половину test данных для валидации
                test_data = self.dish_dataframe[self.dish_dataframe['split'] == 'test']
                val_size = len(test_data) // 2
                self.dish_dataframe = test_data.iloc[:val_size]
            elif split == 'test':
                # Берем вторую половину test данных для тестирования
                test_data = self.dish_dataframe[self.dish_dataframe['split'] == 'test']
                val_size = len(test_data) // 2
                self.dish_dataframe = test_data.iloc[val_size:]
        else:
            # Если нет колонки split, делим вручную
            total_samples = len(self.dish_dataframe)
            train_end = int(0.7 * total_samples)
            val_end = int(0.85 * total_samples)

            if split == 'train':
                self.dish_dataframe = self.dish_dataframe.iloc[:train_end]
            elif split == 'val':
                self.dish_dataframe = self.dish_dataframe.iloc[train_end:val_end]
            elif split == 'test':
                self.dish_dataframe = self.dish_dataframe.iloc[val_end:]

        self.dish_dataframe = self.dish_dataframe.reset_index(drop=True)

        self.ingredients_dataframe = pd.read_csv(ingredients_dataframe_path)

        # Создание словаря ингредиентов для быстрого доступа
        self.ingredient_id_to_name_mapping = dict(
            zip(self.ingredients_dataframe['id'], self.ingredients_dataframe['ingr'])
        )

        # Трансформации для изображений
        if image_transform is None:
            self.image_transform = self._get_default_image_transform(split == 'train')
        else:
            self.image_transform = image_transform

        logger.info(f"Инициализирован датасет для {split}: {len(self.dish_dataframe)} образцов")

    def _get_default_image_transform(self, is_training: bool) -> transforms.Compose:
        """Создание трансформаций по умолчанию для изображений"""
        if is_training:
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                # Легкий поворот от 0 до 10 градусов
                transforms.RandomRotation(degrees=10),
                # Масштабирование до 10%
                transforms.RandomAffine(
                    degrees=0,  # поворот уже добавлен выше
                    scale=(0.9, 1.1),  # масштабирование от 90% до 110%
                ),
                # Незначительные изменения яркости и цветового баланса
                transforms.ColorJitter(
                    brightness=0.1,  # изменение яркости ±10%
                    contrast=0.1,    # изменение контраста ±10%
                    saturation=0.1,  # изменение насыщенности ±10%
                    hue=0.05         # изменение оттенка ±5%
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def _parse_ingredient_ids(self, ingredients_string: str) -> list:
        """Парсинг строки с ID ингредиентов"""
        # Формат: ingr_0000000122;ingr_0000000026;
        ingredient_id_list = []
        for ingredient_full_id in ingredients_string.strip(';').split(';'):
            if ingredient_full_id:
                # Извлекаем числовую часть ID
                numeric_ingredient_id = int(ingredient_full_id.replace('ingr_', ''))
                ingredient_id_list.append(numeric_ingredient_id)
        return ingredient_id_list

    def _create_text_description_from_ingredients(self, ingredient_id_list: list) -> str:
        """Создание текстового описания из списка ингредиентов"""
        ingredient_name_list = []
        for ingredient_id in ingredient_id_list:
            ingredient_name = self.ingredient_id_to_name_mapping.get(ingredient_id, 'Unknown')
            ingredient_name_list.append(ingredient_name)

        # Формируем текст: "Ингредиенты: молоко, мука, яйца"
        text_description = "".join(ingredient_name_list)
        return text_description

    def __len__(self) -> int:
        return len(self.dish_dataframe)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        Returns:
            Dict с ключами:
                - 'image': torch.Tensor размера (3, 224, 224)
                - 'text': str со списком ингредиентов
                - 'total_calories': torch.Tensor с целевым значением калорийности
                - 'total_mass': torch.Tensor с массой блюда
                - 'dish_id': str с ID блюда
        """
        row = self.dish_dataframe.iloc[index]

        dish_id = row['dish_id']
        total_calories = row['total_calories']
        total_mass = row['total_mass']
        ingredients_string = row['ingredients']

        # Загрузка изображения
        image_path = self.images_directory_path / dish_id / 'rgb.png'
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.image_transform(image)
        except Exception as exception:
            logger.warning(f"Ошибка загрузки изображения {image_path}: {exception}")
            # Создаем пустое изображение в случае ошибки
            image_tensor = torch.zeros((3, 224, 224))

        # Обработка ингредиентов
        ingredient_id_list = self._parse_ingredient_ids(ingredients_string)
        text_description = self._create_text_description_from_ingredients(ingredient_id_list)

        return {
            'image': image_tensor,
            'text': text_description,
            'total_calories': torch.tensor(total_calories, dtype=torch.float32),
            'total_mass': torch.tensor(total_mass, dtype=torch.float32),
            'dish_id': dish_id
        }


def create_dataloaders_for_calorie_prediction(
    dish_dataframe_path: str,
    ingredients_dataframe_path: str,
    images_directory_path: str,
    training_batch_size: int = 32,
    validation_batch_size: int = 64,
    test_batch_size: int = 64,
    number_of_worker_processes: int = 4,
    pin_memory_for_faster_transfer: bool = True
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Создание DataLoader'ов для обучения, валидации и тестирования.

    Args:
        dish_dataframe_path: путь к data/dish.csv
        ingredients_dataframe_path: путь к data/ingredients.csv
        images_directory_path: путь к data/images
        training_batch_size: размер батча для обучения
        validation_batch_size: размер батча для валидации
        test_batch_size: размер батча для тестирования
        number_of_worker_processes: количество процессов для загрузки данных
        pin_memory_for_faster_transfer: использовать pin_memory для ускорения

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: training_dataloader, validation_dataloader, test_dataloader
    """

    # Создание датасетов
    training_dataset = CaloriesPredictionDataset(
        dish_dataframe_path=dish_dataframe_path,
        ingredients_dataframe_path=ingredients_dataframe_path,
        images_directory_path=images_directory_path,
        split='train'
    )

    validation_dataset = CaloriesPredictionDataset(
        dish_dataframe_path=dish_dataframe_path,
        ingredients_dataframe_path=ingredients_dataframe_path,
        images_directory_path=images_directory_path,
        split='val'
    )

    test_dataset = CaloriesPredictionDataset(
        dish_dataframe_path=dish_dataframe_path,
        ingredients_dataframe_path=ingredients_dataframe_path,
        images_directory_path=images_directory_path,
        split='test'
    )

    # Создание DataLoader'ов
    training_dataloader = DataLoader(
        training_dataset,
        batch_size=training_batch_size,
        shuffle=True,
        num_workers=number_of_worker_processes,
        pin_memory=pin_memory_for_faster_transfer,
        collate_fn=custom_collate_function_for_multimodal_batch
    )

    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=number_of_worker_processes,
        pin_memory=pin_memory_for_faster_transfer,
        collate_fn=custom_collate_function_for_multimodal_batch
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=number_of_worker_processes,
        pin_memory=pin_memory_for_faster_transfer,
        collate_fn=custom_collate_function_for_multimodal_batch
    )

    logger.info(f"Создан training DataLoader: {len(training_dataloader)} батчей")
    logger.info(f"Создан validation DataLoader: {len(validation_dataloader)} батчей")
    logger.info(f"Создан test DataLoader: {len(test_dataloader)} батчей")

    return training_dataloader, validation_dataloader, test_dataloader


def custom_collate_function_for_multimodal_batch(batch_sample_list):
    """
    Кастомная функция для формирования батча с текстом и изображениями.
    Текст остается списком строк для последующей обработки токенайзером.
    """
    image_tensor_list = []
    text_description_list = []
    total_calories_list = []
    total_mass_list = []
    dish_id_list = []

    for sample in batch_sample_list:
        image_tensor_list.append(sample['image'])
        text_description_list.append(sample['text'])
        total_calories_list.append(sample['total_calories'])
        total_mass_list.append(sample['total_mass'])
        dish_id_list.append(sample['dish_id'])

    return {
        'image': torch.stack(image_tensor_list),
        'text': text_description_list,  # Список строк
        'total_calories': torch.stack(total_calories_list),
        'total_mass': torch.stack(total_mass_list),
        'dish_id': dish_id_list
    }


def print_batch_structure(batch: dict, batch_name: str = "Batch"):
    """
    Детальный вывод структуры батча.

    Args:
        batch: словарь с данными батча
        batch_name: название батча для вывода
    """
    print(f"\n{'='*80}")
    print(f"{batch_name} - Структура батча")
    print(f"{'='*80}")
    print(f"Тип: {type(batch)}")
    print(f"Ключи словаря: {list(batch.keys())}")
    print(f"\nДетальная информация по каждому ключу:")
    print(f"{'-'*80}")

    for key, value in batch.items():
        print(f"\nКлюч: '{key}'")
        print(f"  └─ Тип значения: {type(value)}")

        if isinstance(value, torch.Tensor):
            print(f"  └─ Размерность тензора: {value.shape}")
            print(f"  └─ Тип данных тензора: {value.dtype}")
            print(f"  └─ Устройство: {value.device}")
            print(f"  └─ Требует градиенты: {value.requires_grad}")
            if value.numel() > 0:
                print(f"  └─ Мин значение: {value.min().item():.4f}")
                print(f"  └─ Макс значение: {value.max().item():.4f}")
                print(f"  └─ Среднее значение: {value.mean().item():.4f}")

        elif isinstance(value, list):
            print(f"  └─ Длина списка: {len(value)}")
            print(f"  └─ Тип элементов: {type(value[0]) if len(value) > 0 else 'N/A'}")
            if len(value) > 0:
                if isinstance(value[0], str):
                    print(f"  └─ Первый элемент: '{value[0][:100]}{'...' if len(value[0]) > 100 else ''}'")
                    print(f"  └─ Длина первого элемента: {len(value[0])} символов")
                    if len(value) > 1:
                        print(f"  └─ Длина второго элемента: {len(value[1])} символов")
                else:
                    print(f"  └─ Первые элементы: {value[:3]}")

    print(f"\n{'='*80}\n")

