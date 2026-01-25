import os
# Устанавливаем переменную окружения для отключения warning о tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from tqdm import tqdm
import numpy as np
from pathlib import Path

from model import CaloriesCLIPWithContrastiveLoss
from config import TrainingConfiguration

def train_one_epoch(
    model: CaloriesCLIPWithContrastiveLoss,
    train_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    clip_processor: CLIPProcessor,
    device: torch.device,
    scaler: GradScaler,
    epoch_number: int,
    config: TrainingConfiguration
) -> dict[str, float]:
    """Обучение модели на одной эпохе."""
    model.train()

    total_loss_accumulator = 0.0
    calories_loss_accumulator = 0.0
    mass_loss_accumulator = 0.0
    contrastive_loss_accumulator = 0.0
    number_of_batches = 0

    progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch_number}")

    for batch_index, batch_data in enumerate(progress_bar):
        # Получение данных
        images = batch_data['image'].to(device)
        texts = batch_data['text']
        true_calories = batch_data['total_calories'].to(device)
        true_mass = batch_data['total_mass'].to(device)

        # Нормализация целевых переменных
        if config.NORMALIZE_TARGETS:
            true_calories = (true_calories - config.CALORIES_MEAN) / config.CALORIES_STD
            true_mass = (true_mass - config.MASS_MEAN) / config.MASS_STD

        # Label smoothing (если включен)
        if hasattr(config, 'USE_LABEL_SMOOTHING') and config.USE_LABEL_SMOOTHING:
            smoothing_factor = config.LABEL_SMOOTHING_FACTOR
            # Добавляем небольшой шум к целевым значениям
            true_calories = true_calories + torch.randn_like(true_calories) * smoothing_factor * true_calories.std()
            true_mass = true_mass + torch.randn_like(true_mass) * smoothing_factor * true_mass.std()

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

        # Mixed precision training
        with autocast(enabled=config.USE_MIXED_PRECISION, device_type="cuda"):
            # Прямой проход
            outputs = model(
                pixel_values=images,
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predicted_calories = outputs['predicted_calories']
            predicted_mass = outputs['predicted_mass']

            # Вычисление регрессионных потерь
            if config.REGRESSION_LOSS_TYPE == "mse":
                calories_loss = nn.functional.mse_loss(predicted_calories, true_calories)
                mass_loss = nn.functional.mse_loss(predicted_mass, true_mass)
            elif config.REGRESSION_LOSS_TYPE == "mae":
                calories_loss = nn.functional.l1_loss(predicted_calories, true_calories)
                mass_loss = nn.functional.l1_loss(predicted_mass, true_mass)
            elif config.REGRESSION_LOSS_TYPE == "smooth_l1":
                calories_loss = nn.functional.smooth_l1_loss(predicted_calories, true_calories)
                mass_loss = nn.functional.smooth_l1_loss(predicted_mass, true_mass)
            else:  # huber
                calories_loss = nn.functional.huber_loss(
                    predicted_calories, true_calories, delta=config.HUBER_DELTA
                )
                mass_loss = nn.functional.huber_loss(
                    predicted_mass, true_mass, delta=config.HUBER_DELTA
                )

            # Взвешенная сумма потерь
            regression_loss = (
                config.CALORIES_LOSS_WEIGHT * calories_loss +
                config.MASS_LOSS_WEIGHT * mass_loss
            )

            # Контрастивная потеря
            if config.USE_CONTRASTIVE_LOSS:
                contrastive_loss = model.compute_contrastive_loss(
                    outputs['image_embeddings'],
                    outputs['text_embeddings']
                )
                total_loss = regression_loss + config.CONTRASTIVE_LOSS_WEIGHT * contrastive_loss
            else:
                contrastive_loss = torch.tensor(0.0)
                total_loss = regression_loss

        # Обратное распространение
        optimizer.zero_grad()
        scaler.scale(total_loss).backward()

        # Градиентный клиппинг (важно для стабильности!)
        if hasattr(config, 'USE_GRADIENT_CLIPPING') and config.USE_GRADIENT_CLIPPING:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRADIENT_NORM)

        scaler.step(optimizer)
        scaler.update()

        # Накопление статистики
        total_loss_accumulator += total_loss.item()
        calories_loss_accumulator += calories_loss.item()
        mass_loss_accumulator += mass_loss.item()
        contrastive_loss_accumulator += contrastive_loss.item()
        number_of_batches += 1

        # Обновление прогресс-бара
        if batch_index % config.LOG_TRAINING_EVERY_N_BATCHES == 0:
            progress_bar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'cal': f'{calories_loss.item():.4f}',
                'mass': f'{mass_loss.item():.4f}'
            })

    # Вычисление средних потерь за эпоху
    epoch_metrics = {
        'train_total_loss': total_loss_accumulator / number_of_batches,
        'train_calories_loss': calories_loss_accumulator / number_of_batches,
        'train_mass_loss': mass_loss_accumulator / number_of_batches,
        'train_contrastive_loss': contrastive_loss_accumulator / number_of_batches
    }

    return epoch_metrics


def train_full_pipeline(
    train_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    config: TrainingConfiguration
):
    """Полный цикл обучения модели."""

    # Создание директорий
    config.create_directories()

    # Установка seed для воспроизводимости
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    # Инициализация модели и процессора
    print("Инициализация модели и процессора...")
    clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)

    model = CaloriesCLIPWithContrastiveLoss(
        clip_model_name=config.CLIP_MODEL_NAME,
        freeze_clip_encoder=config.FREEZE_CLIP_ENCODER,
        hidden_dimension_size=config.HIDDEN_DIMENSION_SIZE,
        dropout_probability=config.DROPOUT_PROBABILITY,
        temperature_for_contrastive_loss=config.TEMPERATURE_FOR_CONTRASTIVE_LOSS
    )

    model.to(config.DEVICE)
    print(f"Модель перенесена на устройство: {config.DEVICE}")

    # Инициализация оптимизатора
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    # Инициализация scheduler с правильными параметрами
    scheduler = None
    if config.USE_LEARNING_RATE_SCHEDULER:
        if config.SCHEDULER_TYPE == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config.NUMBER_OF_EPOCHS - config.WARMUP_EPOCHS,
                eta_min=config.MIN_LEARNING_RATE
            )
        elif config.SCHEDULER_TYPE == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.NUMBER_OF_EPOCHS // 3,
                gamma=0.1
            )
        elif config.SCHEDULER_TYPE == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=getattr(config, 'SCHEDULER_FACTOR', 0.5),
                patience=getattr(config, 'SCHEDULER_PATIENCE', 3),
                min_lr=getattr(config, 'SCHEDULER_MIN_LR', 1e-7)
            )

    # Инициализация GradScaler для mixed precision
    scaler = GradScaler(enabled=config.USE_MIXED_PRECISION)

    # Переменные для отслеживания лучшей модели
    best_validation_metric = float('inf')
    best_calories_mae = float('inf')  # Отдельно отслеживаем MAE калорий
    epochs_without_improvement = 0

    # Вывод конфигурации
    config.print_configuration()

    print("\n" + "=" * 80)
    print("НАЧАЛО ОБУЧЕНИЯ")
    print("=" * 80 + "\n")

    # Основной цикл обучения
    for epoch in range(1, config.NUMBER_OF_EPOCHS + 1):
        print(f"\n{'=' * 80}")
        print(f"ЭПОХА {epoch}/{config.NUMBER_OF_EPOCHS}")
        print(f"{'=' * 80}")

        # Обучение
        train_metrics = train_one_epoch(
            model=model,
            train_dataloader=train_dataloader,
            optimizer=optimizer,
            clip_processor=clip_processor,
            device=config.DEVICE,
            scaler=scaler,
            epoch_number=epoch,
            config=config
        )

        # Валидация
        validation_metrics = validate_one_epoch(
            model=model,
            validation_dataloader=validation_dataloader,
            clip_processor=clip_processor,
            device=config.DEVICE,
            config=config
        )

        # Вывод метрик
        print(f"\nРезультаты эпохи {epoch}:")
        print(f"  Train Loss:       {train_metrics['train_total_loss']:.4f}")
        print(f"  Val Loss:         {validation_metrics['validation_total_loss']:.4f}")
        print(f"  Overfitting Gap:  {validation_metrics['validation_total_loss'] - train_metrics['train_total_loss']:.4f}")
        print(f"  Val Calories MAE: {validation_metrics['validation_calories_mae']:.2f} kcal")
        print(f"  Val Mass MAE:     {validation_metrics['validation_mass_mae']:.2f} g")
        print(f"  Val Total MAE:    {validation_metrics['validation_total_mae']:.2f}")

        # Обновление learning rate
        if config.USE_LEARNING_RATE_SCHEDULER and scheduler is not None:
            if config.SCHEDULER_TYPE == "reduce_on_plateau":
                # Используем calories MAE для scheduler
                scheduler.step(validation_metrics['validation_calories_mae'])
            elif epoch > config.WARMUP_EPOCHS:
                scheduler.step()

            current_learning_rate = optimizer.param_groups[0]['lr']
            print(f"  Learning Rate:    {current_learning_rate:.6f}")

        # Проверка условия остановки при MAE < 50
        if validation_metrics['validation_calories_mae'] < 50.0:
            print(f"\n🎯 ДОСТИГНУТА ЦЕЛЕВАЯ ТОЧНОСТЬ!")
            print(f"   Calories MAE = {validation_metrics['validation_calories_mae']:.2f} < 50 kcal")

            # Сохранение финальной модели
            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_validation_metric': validation_metrics['validation_calories_mae'],
                'train_metrics': train_metrics,
                'validation_metrics': validation_metrics,
                'config': {
                    'clip_model_name': config.CLIP_MODEL_NAME,
                    'hidden_dimension_size': config.HIDDEN_DIMENSION_SIZE,
                    'dropout_probability': config.DROPOUT_PROBABILITY,
                    'normalize_targets': config.NORMALIZE_TARGETS,
                    'calories_mean': config.CALORIES_MEAN,
                    'calories_std': config.CALORIES_STD,
                    'mass_mean': config.MASS_MEAN,
                    'mass_std': config.MASS_STD,
                }
            }
            torch.save(checkpoint_data, config.BEST_MODEL_SAVE_PATH)
            print(f"   Модель сохранена: {config.BEST_MODEL_SAVE_PATH}")

            best_validation_metric = validation_metrics['validation_calories_mae']
            break

        # Сохранение лучшей модели (по calories MAE, не по loss!)
        current_calories_mae = validation_metrics['validation_calories_mae']

        if current_calories_mae < best_calories_mae:
            best_calories_mae = current_calories_mae
            best_validation_metric = validation_metrics[config.SAVE_BEST_MODEL_BY_METRIC]
            epochs_without_improvement = 0

            # Сохранение checkpoint
            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_validation_metric': best_validation_metric,
                'best_calories_mae': best_calories_mae,
                'train_metrics': train_metrics,
                'validation_metrics': validation_metrics,
                'config': {
                    'clip_model_name': config.CLIP_MODEL_NAME,
                    'hidden_dimension_size': config.HIDDEN_DIMENSION_SIZE,
                    'dropout_probability': config.DROPOUT_PROBABILITY,
                    'normalize_targets': config.NORMALIZE_TARGETS,
                    'calories_mean': config.CALORIES_MEAN,
                    'calories_std': config.CALORIES_STD,
                    'mass_mean': config.MASS_MEAN,
                    'mass_std': config.MASS_STD,
                }
            }

            torch.save(checkpoint_data, config.BEST_MODEL_SAVE_PATH)
            print(f"  ✓ Лучшая модель сохранена! (Calories MAE: {best_calories_mae:.2f})")
        else:
            epochs_without_improvement += 1
            print(f"  Без улучшения: {epochs_without_improvement} эпох")

        # Периодическое сохранение checkpoint
        if epoch % config.SAVE_CHECKPOINT_EVERY_N_EPOCHS == 0:
            checkpoint_path = config.CHECKPOINT_SAVE_DIRECTORY / f"checkpoint_epoch_{epoch}.pth"
            checkpoint_data = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'validation_metrics': validation_metrics,
            }
            torch.save(checkpoint_data, checkpoint_path)
            print(f"  Checkpoint сохранен: {checkpoint_path}")

        # Early stopping
        if config.USE_EARLY_STOPPING:
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n⚠ Early stopping: нет улучшения за {config.EARLY_STOPPING_PATIENCE} эпох")
                print(f"   Лучший Calories MAE: {best_calories_mae:.2f}")
                break

    print("\n" + "=" * 80)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 80)
    print(f"Лучший Calories MAE: {best_calories_mae:.2f}")
    print(f"Лучшая валидационная метрика: {best_validation_metric:.4f}")
    print(f"Лучшая модель сохранена в: {config.BEST_MODEL_SAVE_PATH}")

    return model, best_validation_metric


def validate_one_epoch(
    model: CaloriesCLIPWithContrastiveLoss,
    validation_dataloader: DataLoader,
    clip_processor: CLIPProcessor,
    device: torch.device,
    config: TrainingConfiguration
) -> dict[str, float]:
    """Валидация модели на одной эпохе."""
    model.eval()

    total_loss_accumulator = 0.0
    calories_loss_accumulator = 0.0
    mass_loss_accumulator = 0.0
    number_of_batches = 0

    all_predicted_calories = []
    all_true_calories = []
    all_predicted_mass = []
    all_true_mass = []

    with torch.no_grad():
        for batch_data in tqdm(validation_dataloader, desc="Validation"):
            # Получение данных
            images = batch_data['image'].to(device)
            texts = batch_data['text']
            true_calories = batch_data['total_calories'].to(device)
            true_mass = batch_data['total_mass'].to(device)

            # Сохранение оригинальных значений для MAE
            all_true_calories.extend(true_calories.cpu().numpy())
            all_true_mass.extend(true_mass.cpu().numpy())

            # Нормализация целевых переменных
            if config.NORMALIZE_TARGETS:
                true_calories_normalized = (true_calories - config.CALORIES_MEAN) / config.CALORIES_STD
                true_mass_normalized = (true_mass - config.MASS_MEAN) / config.MASS_STD
            else:
                true_calories_normalized = true_calories
                true_mass_normalized = true_mass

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

            # Денормализация предсказаний для MAE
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

            all_predicted_calories.extend(predicted_calories.cpu().numpy())
            all_predicted_mass.extend(predicted_mass.cpu().numpy())

            # Вычисление потерь на нормализованных данных
            if config.REGRESSION_LOSS_TYPE == "mse":
                calories_loss = nn.functional.mse_loss(
                    predicted_calories_normalized, true_calories_normalized
                )
                mass_loss = nn.functional.mse_loss(
                    predicted_mass_normalized, true_mass_normalized
                )
            elif config.REGRESSION_LOSS_TYPE == "mae":
                calories_loss = nn.functional.l1_loss(
                    predicted_calories_normalized, true_calories_normalized
                )
                mass_loss = nn.functional.l1_loss(
                    predicted_mass_normalized, true_mass_normalized
                )
            elif config.REGRESSION_LOSS_TYPE == "smooth_l1":
                calories_loss = nn.functional.smooth_l1_loss(
                    predicted_calories_normalized, true_calories_normalized
                )
                mass_loss = nn.functional.smooth_l1_loss(
                    predicted_mass_normalized, true_mass_normalized
                )
            else:  # huber
                calories_loss = nn.functional.huber_loss(
                    predicted_calories_normalized, true_calories_normalized,
                    delta=config.HUBER_DELTA
                )
                mass_loss = nn.functional.huber_loss(
                    predicted_mass_normalized, true_mass_normalized,
                    delta=config.HUBER_DELTA
                )

            total_loss = (
                config.CALORIES_LOSS_WEIGHT * calories_loss +
                config.MASS_LOSS_WEIGHT * mass_loss
            )

            total_loss_accumulator += total_loss.item()
            calories_loss_accumulator += calories_loss.item()
            mass_loss_accumulator += mass_loss.item()
            number_of_batches += 1

    # Вычисление MAE на оригинальных (денормализованных) значениях
    predicted_calories_array = np.array(all_predicted_calories)
    true_calories_array = np.array(all_true_calories)
    predicted_mass_array = np.array(all_predicted_mass)
    true_mass_array = np.array(all_true_mass)

    calories_mae = np.mean(np.abs(predicted_calories_array - true_calories_array))
    mass_mae = np.mean(np.abs(predicted_mass_array - true_mass_array))

    validation_metrics = {
        'validation_total_loss': total_loss_accumulator / number_of_batches,
        'validation_calories_loss': calories_loss_accumulator / number_of_batches,
        'validation_mass_loss': mass_loss_accumulator / number_of_batches,
        'validation_calories_mae': float(calories_mae),
        'validation_mass_mae': float(mass_mae),
        'validation_total_mae': float((calories_mae + mass_mae) / 2)
    }

    return validation_metrics