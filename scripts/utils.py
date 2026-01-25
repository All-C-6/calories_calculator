import torch
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from pathlib import Path


def compute_dataset_statistics(
    dataloader: torch.utils.data.DataLoader
) -> Dict[str, float]:
    """
    Вычисление статистики датасета для нормализации.

    Args:
        dataloader: DataLoader с данными

    Returns:
        Словарь со средними значениями и стандартными отклонениями
    """
    all_calories = []
    all_mass = []

    print("Вычисление статистики датасета...")
    for batch in dataloader:
        all_calories.extend(batch['total_calories'].numpy())
        all_mass.extend(batch['total_mass'].numpy())

    calories_array = np.array(all_calories)
    mass_array = np.array(all_mass)

    statistics = {
        'calories_mean': float(np.mean(calories_array)),
        'calories_std': float(np.std(calories_array)),
        'calories_min': float(np.min(calories_array)),
        'calories_max': float(np.max(calories_array)),
        'mass_mean': float(np.mean(mass_array)),
        'mass_std': float(np.std(mass_array)),
        'mass_min': float(np.min(mass_array)),
        'mass_max': float(np.max(mass_array)),
        'number_of_samples': len(all_calories)
    }

    print("\nСтатистика датасета:")
    print(f"  Количество образцов: {statistics['number_of_samples']}")
    print(f"  Калорийность:")
    print(f"    Среднее: {statistics['calories_mean']:.2f}")
    print(f"    Std:     {statistics['calories_std']:.2f}")
    print(f"    Min:     {statistics['calories_min']:.2f}")
    print(f"    Max:     {statistics['calories_max']:.2f}")
    print(f"  Масса:")
    print(f"    Среднее: {statistics['mass_mean']:.2f}")
    print(f"    Std:     {statistics['mass_std']:.2f}")
    print(f"    Min:     {statistics['mass_min']:.2f}")
    print(f"    Max:     {statistics['mass_max']:.2f}")

    return statistics


def visualize_predictions(
    true_calories_list: List[float],
    predicted_calories_list: List[float],
    true_mass_list: List[float],
    predicted_mass_list: List[float],
    save_path: Path = None
):
    """
    Визуализация предсказаний vs истинных значений.

    Args:
        true_calories_list: Список истинных значений калорий
        predicted_calories_list: Список предсказанных значений калорий
        true_mass_list: Список истинных значений массы
        predicted_mass_list: Список предсказанных значений массы
        save_path: Путь для сохранения графика
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # График для калорийности
    axes[0].scatter(true_calories_list, predicted_calories_list, alpha=0.5)
    axes[0].plot(
        [min(true_calories_list), max(true_calories_list)],
        [min(true_calories_list), max(true_calories_list)],
        'r--', linewidth=2
    )
    axes[0].set_xlabel('True Calories (kcal)', fontsize=12)
    axes[0].set_ylabel('Predicted Calories (kcal)', fontsize=12)
    axes[0].set_title('Calories Prediction', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # График для массы
    axes[1].scatter(true_mass_list, predicted_mass_list, alpha=0.5, color='green')
    axes[1].plot(
        [min(true_mass_list), max(true_mass_list)],
        [min(true_mass_list), max(true_mass_list)],
        'r--', linewidth=2
    )
    axes[1].set_xlabel('True Mass (g)', fontsize=12)
    axes[1].set_ylabel('Predicted Mass (g)', fontsize=12)
    axes[1].set_title('Mass Prediction', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"График сохранен: {save_path}")

    plt.show()


def count_model_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Подсчет количества параметров в модели.

    Args:
        model: PyTorch модель

    Returns:
        Словарь с информацией о параметрах
    """
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_parameters = total_parameters - trainable_parameters

    parameters_info = {
        'total_parameters': total_parameters,
        'trainable_parameters': trainable_parameters,
        'frozen_parameters': frozen_parameters,
        'total_parameters_millions': total_parameters / 1e6,
        'trainable_parameters_millions': trainable_parameters / 1e6
    }

    print("\nИнформация о параметрах модели:")
    print(f"  Всего параметров:       {total_parameters:,} ({parameters_info['total_parameters_millions']:.2f}M)")
    print(f"  Обучаемых параметров:   {trainable_parameters:,} ({parameters_info['trainable_parameters_millions']:.2f}M)")
    print(f"  Замороженных параметров: {frozen_parameters:,}")

    return parameters_info


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device
) -> Tuple[torch.nn.Module, Dict]:
    """
    Загрузка модели из checkpoint.

    Args:
        checkpoint_path: Путь к checkpoint файлу
        device: Устройство для загрузки модели

    Returns:
        Кортеж (модель, конфигурация)
    """
    from model import CaloriesCLIPWithContrastiveLoss

    print(f"Загрузка модели из: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Создание модели с теми же параметрами
    model_config = checkpoint.get('config', {})
    model = CaloriesCLIPWithContrastiveLoss(
        clip_model_name=model_config.get('clip_model_name', 'openai/clip-vit-base-patch32'),
        hidden_dimension_size=model_config.get('hidden_dimension_size', 512),
        dropout_probability=model_config.get('dropout_probability', 0.3)
    )

    # Загрузка весов
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"✓ Модель загружена успешно")
    print(f"  Эпоха: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Лучшая метрика: {checkpoint.get('best_validation_metric', 'N/A')}")

    return model, model_config