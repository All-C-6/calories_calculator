import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import torch
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_simple_batch_visualization(dataloader, number_of_samples_to_show: int = 9):
    """
    Простая визуализация сетки образцов из батча.

    Args:
        dataloader: DataLoader для визуализации
        number_of_samples_to_show: количество образцов для отображения
    """
    # Получение одного батча
    batch = next(iter(dataloader))

    # Вычисление размера сетки
    grid_rows = int(np.sqrt(number_of_samples_to_show))
    grid_cols = int(np.ceil(number_of_samples_to_show / grid_rows))

    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(16, 12))
    fig.suptitle('Образцы из датасета калорийности блюд', fontsize=16, fontweight='bold')

    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for idx, ax in enumerate(axes_flat):
        if idx < min(number_of_samples_to_show, batch['image'].shape[0]):
            # Денормализация изображения
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])

            image_array = batch['image'][idx].cpu().numpy().transpose(1, 2, 0)
            image_array = image_array * std + mean
            image_array = np.clip(image_array, 0, 1)

            # Отображение
            ax.imshow(image_array)
            ax.axis('off')

            # Информация
            calories = batch['total_calories'][idx].item()
            mass = batch['total_mass'][idx].item()
            dish_id = batch['dish_id'][idx]

            # Ингредиенты (первые 3)
            ingredients_text = batch['text'][idx]
            ingredients_short = ingredients_text.replace('Ингредиенты: ', '').split(',')[:3]
            ingredients_display = ', '.join(ingredients_short) + '...'

            title_text = f"{dish_id}\n{calories:.0f} kcal | {mass:.0f}г\n{ingredients_display}"
            ax.set_title(title_text, fontsize=8, pad=5)
        else:
            ax.axis('off')

    plt.tight_layout()
    plt.show()


# Использование простой визуализации
if __name__ == "__main__":
    training_dataloader, _ = create_dataloaders_for_calorie_prediction(
        dish_dataframe_path='data/dish.csv',
        ingredients_dataframe_path='data/ingredients.csv',
        images_directory_path='data/images',
        training_batch_size=16
    )

    create_simple_batch_visualization(training_dataloader, number_of_samples_to_show=9)