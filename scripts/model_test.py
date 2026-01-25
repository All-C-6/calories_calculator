import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from typing import Dict, Tuple
from tqdm import tqdm
import numpy as np

from config import TrainingConfiguration
from model import CaloriesCLIPWithContrastiveLoss

def test_model(
    model: CaloriesCLIPWithContrastiveLoss,
    test_dataloader: DataLoader,
    clip_processor: CLIPProcessor,
    device: torch.device,
    config: TrainingConfiguration,
    verbose: bool = True
) -> dict[str, float]:
    """
    Тестирование модели на тестовой выборке.

    Args:
        model: Обученная модель
        test_dataloader: DataLoader с тестовыми данными
        clip_processor: CLIP процессор для токенизации
        device: Устройство для вычислений (cuda/cpu)
        config: Конфигурация обучения
        verbose: Выводить ли подробную информацию

    Returns:
        Словарь с метриками тестирования
    """
    model.eval()

    all_predicted_calories = []
    all_true_calories = []
    all_predicted_mass = []
    all_true_mass = []

    # Для вычисления дополнительных метрик
    absolute_errors_calories = []
    absolute_errors_mass = []
    squared_errors_calories = []
    squared_errors_mass = []

    if verbose:
        print("\n" + "=" * 80)
        print("ТЕСТИРОВАНИЕ МОДЕЛИ")
        print("=" * 80 + "\n")

    with torch.no_grad():
        test_iterator = tqdm(test_dataloader, desc="Testing") if verbose else test_dataloader

        for batch_data in test_iterator:
            # Получение данных
            images = batch_data['image'].to(device)
            texts = batch_data['text']
            true_calories = batch_data['total_calories'].to(device)
            true_mass = batch_data['total_mass'].to(device)

            # Сохранение оригинальных значений
            all_true_calories.extend(true_calories.cpu().numpy())
            all_true_mass.extend(true_mass.cpu().numpy())

            # Токенизация текста
            text_inputs = clip_processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            )

            input_ids = text_inputs['input_ids'].to(device)
            attention_mask = text_inputs['attention_mask'].to(device)

            # Прямой проход
            outputs = model(
                pixel_values=images,
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predicted_calories_normalized = outputs['predicted_calories']
            predicted_mass_normalized = outputs['predicted_mass']

            # Денормализация предсказаний
            if config.NORMALIZE_TARGETS:
                predicted_calories = (
                    predicted_calories_normalized * config.CALORIES_STD + config.CALORIES_MEAN
                )
                predicted_mass = (
                    predicted_mass_normalized * config.MASS_STD + config.MASS_MEAN
                )
            else:
                predicted_calories = predicted_calories_normalized
                predicted_mass = predicted_mass_normalized

            # Сохранение предсказаний
            predicted_calories_np = predicted_calories.cpu().numpy()
            predicted_mass_np = predicted_mass.cpu().numpy()
            true_calories_np = true_calories.cpu().numpy()
            true_mass_np = true_mass.cpu().numpy()

            all_predicted_calories.extend(predicted_calories_np)
            all_predicted_mass.extend(predicted_mass_np)

            # Вычисление ошибок для каждого примера
            batch_abs_errors_cal = np.abs(predicted_calories_np - true_calories_np)
            batch_abs_errors_mass = np.abs(predicted_mass_np - true_mass_np)

            absolute_errors_calories.extend(batch_abs_errors_cal)
            absolute_errors_mass.extend(batch_abs_errors_mass)

            squared_errors_calories.extend(batch_abs_errors_cal ** 2)
            squared_errors_mass.extend(batch_abs_errors_mass ** 2)

    # Преобразование в numpy arrays
    predicted_calories_array = np.array(all_predicted_calories)
    true_calories_array = np.array(all_true_calories)
    predicted_mass_array = np.array(all_predicted_mass)
    true_mass_array = np.array(all_true_mass)

    absolute_errors_calories = np.array(absolute_errors_calories)
    absolute_errors_mass = np.array(absolute_errors_mass)
    squared_errors_calories = np.array(squared_errors_calories)
    squared_errors_mass = np.array(squared_errors_mass)

    # Вычисление метрик для калорий
    calories_mae = np.mean(absolute_errors_calories)
    calories_rmse = np.sqrt(np.mean(squared_errors_calories))
    calories_mape = np.mean(np.abs((true_calories_array - predicted_calories_array) / 
                                    (true_calories_array + 1e-8))) * 100
    calories_median_ae = np.median(absolute_errors_calories)
    calories_std_ae = np.std(absolute_errors_calories)

    # Вычисление метрик для массы
    mass_mae = np.mean(absolute_errors_mass)
    mass_rmse = np.sqrt(np.mean(squared_errors_mass))
    mass_mape = np.mean(np.abs((true_mass_array - predicted_mass_array) / 
                                (true_mass_array + 1e-8))) * 100
    mass_median_ae = np.median(absolute_errors_mass)
    mass_std_ae = np.std(absolute_errors_mass)

    # Вычисление R² score
    calories_r2 = 1 - (np.sum(squared_errors_calories) / 
                       np.sum((true_calories_array - np.mean(true_calories_array)) ** 2))
    mass_r2 = 1 - (np.sum(squared_errors_mass) / 
                   np.sum((true_mass_array - np.mean(true_mass_array)) ** 2))

    # Процент предсказаний с ошибкой менее определенного порога
    calories_within_10_percent = np.mean(absolute_errors_calories / (true_calories_array + 1e-8) < 0.1) * 100
    calories_within_20_percent = np.mean(absolute_errors_calories / (true_calories_array + 1e-8) < 0.2) * 100
    calories_within_50_kcal = np.mean(absolute_errors_calories < 50) * 100
    calories_within_100_kcal = np.mean(absolute_errors_calories < 100) * 100

    mass_within_10_percent = np.mean(absolute_errors_mass / (true_mass_array + 1e-8) < 0.1) * 100
    mass_within_20_percent = np.mean(absolute_errors_mass / (true_mass_array + 1e-8) < 0.2) * 100
    mass_within_50_g = np.mean(absolute_errors_mass < 50) * 100
    mass_within_100_g = np.mean(absolute_errors_mass < 100) * 100

    # Формирование словаря с результатами
    test_metrics = {
        # Калории
        'test_calories_mae': float(calories_mae),
        'test_calories_rmse': float(calories_rmse),
        'test_calories_mape': float(calories_mape),
        'test_calories_median_ae': float(calories_median_ae),
        'test_calories_std_ae': float(calories_std_ae),
        'test_calories_r2': float(calories_r2),
        'test_calories_within_10_percent': float(calories_within_10_percent),
        'test_calories_within_20_percent': float(calories_within_20_percent),
        'test_calories_within_50_kcal': float(calories_within_50_kcal),
        'test_calories_within_100_kcal': float(calories_within_100_kcal),

        # Масса
        'test_mass_mae': float(mass_mae),
        'test_mass_rmse': float(mass_rmse),
        'test_mass_mape': float(mass_mape),
        'test_mass_median_ae': float(mass_median_ae),
        'test_mass_std_ae': float(mass_std_ae),
        'test_mass_r2': float(mass_r2),
        'test_mass_within_10_percent': float(mass_within_10_percent),
        'test_mass_within_20_percent': float(mass_within_20_percent),
        'test_mass_within_50_g': float(mass_within_50_g),
        'test_mass_within_100_g': float(mass_within_100_g),

        # Общие метрики
        'test_total_mae': float((calories_mae + mass_mae) / 2),
        'test_number_of_samples': len(true_calories_array),
    }

    # Вывод результатов
    if verbose:
        print("\n" + "=" * 80)
        print("РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
        print("=" * 80 + "\n")

        print(f"Количество тестовых примеров: {test_metrics['test_number_of_samples']}\n")

        print("📊 МЕТРИКИ ДЛЯ КАЛОРИЙ:")
        print(f"  MAE (Mean Absolute Error):     {calories_mae:.2f} kcal")
        print(f"  RMSE (Root Mean Squared Error): {calories_rmse:.2f} kcal")
        print(f"  MAPE (Mean Absolute % Error):   {calories_mape:.2f}%")
        print(f"  Median Absolute Error:          {calories_median_ae:.2f} kcal")
        print(f"  Std of Absolute Error:          {calories_std_ae:.2f} kcal")
        print(f"  R² Score:                       {calories_r2:.4f}")
        print(f"\n  Точность предсказаний:")
        print(f"    Ошибка < 10%:    {calories_within_10_percent:.1f}% примеров")
        print(f"    Ошибка < 20%:    {calories_within_20_percent:.1f}% примеров")
        print(f"    Ошибка < 50 kcal: {calories_within_50_kcal:.1f}% примеров")
        print(f"    Ошибка < 100 kcal: {calories_within_100_kcal:.1f}% примеров")

        print(f"\n📊 МЕТРИКИ ДЛЯ МАССЫ:")
        print(f"  MAE (Mean Absolute Error):     {mass_mae:.2f} g")
        print(f"  RMSE (Root Mean Squared Error): {mass_rmse:.2f} g")
        print(f"  MAPE (Mean Absolute % Error):   {mass_mape:.2f}%")
        print(f"  Median Absolute Error:          {mass_median_ae:.2f} g")
        print(f"  Std of Absolute Error:          {mass_std_ae:.2f} g")
        print(f"  R² Score:                       {mass_r2:.4f}")
        print(f"\n  Точность предсказаний:")
        print(f"    Ошибка < 10%:   {mass_within_10_percent:.1f}% примеров")
        print(f"    Ошибка < 20%:   {mass_within_20_percent:.1f}% примеров")
        print(f"    Ошибка < 50 g:  {mass_within_50_g:.1f}% примеров")
        print(f"    Ошибка < 100 g: {mass_within_100_g:.1f}% примеров")

        print(f"\n📊 ОБЩИЕ МЕТРИКИ:")
        print(f"  Средний MAE:  {test_metrics['test_total_mae']:.2f}")

        # Статистика по диапазонам ошибок
        print(f"\n📈 РАСПРЕДЕЛЕНИЕ ОШИБОК (КАЛОРИИ):")
        error_ranges = [
            (0, 25, "Отлично"),
            (25, 50, "Хорошо"),
            (50, 100, "Приемлемо"),
            (100, 200, "Плохо"),
            (200, float('inf'), "Очень плохо")
        ]

        for min_err, max_err, label in error_ranges:
            count = np.sum((absolute_errors_calories >= min_err) & 
                          (absolute_errors_calories < max_err))
            percentage = (count / len(absolute_errors_calories)) * 100
            print(f"  {min_err:>3}-{max_err if max_err != float('inf') else '∞':>3} kcal ({label:>12}): "
                  f"{count:>4} примеров ({percentage:>5.1f}%)")

        print(f"\n📈 РАСПРЕДЕЛЕНИЕ ОШИБОК (МАССА):")
        mass_error_ranges = [
            (0, 20, "Отлично"),
            (20, 50, "Хорошо"),
            (50, 100, "Приемлемо"),
            (100, 200, "Плохо"),
            (200, float('inf'), "Очень плохо")
        ]

        for min_err, max_err, label in mass_error_ranges:
            count = np.sum((absolute_errors_mass >= min_err) & 
                          (absolute_errors_mass < max_err))
            percentage = (count / len(absolute_errors_mass)) * 100
            print(f"  {min_err:>3}-{max_err if max_err != float('inf') else '∞':>3} g ({label:>12}): "
                  f"{count:>4} примеров ({percentage:>5.1f}%)")

        print("\n" + "=" * 80)
        print(f"🎯 ИТОГОВЫЙ MAE ДЛЯ КАЛОРИЙ: {calories_mae:.2f} kcal")
        print(f"🎯 ИТОГОВЫЙ MAE ДЛЯ МАССЫ: {mass_mae:.2f} g")
        print("=" * 80 + "\n")

    return test_metrics


def load_and_test_model(
    checkpoint_path: str,
    test_dataloader: DataLoader,
    config: TrainingConfiguration,
    device: torch.device = None
) -> dict[str, float]:
    """
    Загрузка сохраненной модели и тестирование.

    Args:
        checkpoint_path: Путь к сохраненному checkpoint
        test_dataloader: DataLoader с тестовыми данными
        config: Конфигурация обучения
        device: Устройство для вычислений

    Returns:
        Словарь с метриками тестирования
    """
    if device is None:
        device = config.DEVICE

    print(f"Загрузка модели из: {checkpoint_path}")

    # Загрузка checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Восстановление конфигурации модели из checkpoint
    model_config = checkpoint.get('config', {})

    # Инициализация процессора
    clip_processor = CLIPProcessor.from_pretrained(
        model_config.get('clip_model_name', config.CLIP_MODEL_NAME)
    )

    # Инициализация модели
    model = CaloriesCLIPWithContrastiveLoss(
        clip_model_name=model_config.get('clip_model_name', config.CLIP_MODEL_NAME),
        freeze_clip_encoder=config.FREEZE_CLIP_ENCODER,
        hidden_dimension_size=model_config.get('hidden_dimension_size', config.HIDDEN_DIMENSION_SIZE),
        dropout_probability=model_config.get('dropout_probability', config.DROPOUT_PROBABILITY),
        temperature_for_contrastive_loss=config.TEMPERATURE_FOR_CONTRASTIVE_LOSS
    )

    # Загрузка весов
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    print(f"✓ Модель загружена успешно")
    print(f"  Эпоха: {checkpoint.get('epoch', 'N/A')}")
    if 'best_calories_mae' in checkpoint:
        print(f"  Best Calories MAE (при обучении): {checkpoint['best_calories_mae']:.2f}")

    # Обновление конфигурации нормализации из checkpoint
    if model_config.get('normalize_targets', False):
        config.NORMALIZE_TARGETS = True
        config.CALORIES_MEAN = model_config.get('calories_mean', config.CALORIES_MEAN)
        config.CALORIES_STD = model_config.get('calories_std', config.CALORIES_STD)
        config.MASS_MEAN = model_config.get('mass_mean', config.MASS_MEAN)
        config.MASS_STD = model_config.get('mass_std', config.MASS_STD)

    # Тестирование
    test_metrics = test_model(
        model=model,
        test_dataloader=test_dataloader,
        clip_processor=clip_processor,
        device=device,
        config=config,
        verbose=True
    )

    return test_metrics


# Пример использования:
if __name__ == "__main__":
    # Вариант 1: Тестирование уже загруженной модели
    """
    test_metrics = test_model(
        model=trained_model,
        test_dataloader=test_dataloader,
        clip_processor=clip_processor,
        device=config.DEVICE,
        config=config,
        verbose=True
    )
    """

    # Вариант 2: Загрузка модели из checkpoint и тестирование
    """
    test_metrics = load_and_test_model(
        checkpoint_path="checkpoints/best_model.pth",
        test_dataloader=test_dataloader,
        config=config
    )

    # Сохранение результатов тестирования
    import json
    with open("test_results.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    """