import torch
from pathlib import Path


class TrainingConfiguration:
    """Конфигурация для обучения модели калорийности на основе CLIP."""

    # ==================== Параметры модели ====================
    CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

    FREEZE_CLIP_ENCODER = False  # True для fine-tuning только голов регрессии
    HIDDEN_DIMENSION_SIZE = 512
    DROPOUT_PROBABILITY = 0.35

    # ==================== Параметры обучения ====================
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-5
    WEIGHT_DECAY = 0.01
    NUMBER_OF_EPOCHS = 50

    # Scheduler параметры - одно из ключевых решений - SCHEDULER_TYPE
    USE_LEARNING_RATE_SCHEDULER = True
    SCHEDULER_TYPE = "reduce_on_plateau"  # "cosine", "step", "cosine"
    SCHEDULER_PATIENCE = 3  # уменьшаем LR если нет улучшения 3 эпохи
    SCHEDULER_FACTOR = 0.5  # уменьшаем LR в 2 раза
    SCHEDULER_MIN_LR = 1e-7
    WARMUP_EPOCHS = 5

    # ==================== Параметры потерь ====================
    USE_CONTRASTIVE_LOSS = True
    CONTRASTIVE_LOSS_WEIGHT = 0.1
    TEMPERATURE_FOR_CONTRASTIVE_LOSS = 0.07

    # Веса для разных компонент потерь
    CALORIES_LOSS_WEIGHT = 1.0
    MASS_LOSS_WEIGHT = 1.0

    USE_GRADIENT_CLIPPING = True
    MAX_GRADIENT_NORM = 1.0
    USE_LABEL_SMOOTHING = True
    LABEL_SMOOTHING_FACTOR = 0.1

    # Тип функции потерь для регрессии
    REGRESSION_LOSS_TYPE = "smooth_l1"  # "mse", "mae", "smooth_l1", "huber"
    HUBER_DELTA = 1.0  # Параметр для Huber loss

    # ==================== Нормализация целевых переменных ====================
    # Рекомендуется для стабильности обучения
    NORMALIZE_TARGETS = True

    # Статистика для нормализации (заполнить после анализа датасета)
    CALORIES_MEAN = 250.0
    CALORIES_STD = 150.0
    MASS_MEAN = 200.0
    MASS_STD = 100.0

    # ==================== Пути для сохранения ====================
    CHECKPOINT_SAVE_DIRECTORY = Path("./checkpoints")
    LOGS_DIRECTORY = Path("./logs")
    BEST_MODEL_SAVE_PATH = CHECKPOINT_SAVE_DIRECTORY / "best_model.pth"

    # ==================== Параметры сохранения ====================
    SAVE_CHECKPOINT_EVERY_N_EPOCHS = 5
    SAVE_BEST_MODEL_BY_METRIC = "validation_total_loss"  # или "validation_calories_mae"

    # ==================== Устройство и вычисления ====================
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUMBER_OF_DATALOADER_WORKERS = 4
    PIN_MEMORY = True if torch.cuda.is_available() else False

    # Mixed precision training
    USE_MIXED_PRECISION = True if torch.cuda.is_available() else False

    # ==================== Аугментации ====================
    USE_IMAGE_AUGMENTATIONS = True
    IMAGE_AUGMENTATION_PROBABILITY = 0.5

    # ==================== Early Stopping ====================
    USE_EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 15
    EARLY_STOPPING_MIN_DELTA = 0.1

    # ==================== Логирование ====================
    LOG_TRAINING_EVERY_N_BATCHES = 50
    USE_TENSORBOARD = True
    USE_WANDB = False
    WANDB_PROJECT_NAME = "calories-clip-regression"

    # ==================== Воспроизводимость ====================
    RANDOM_SEED = 42

    @classmethod
    def create_directories(cls):
        """Создание необходимых директорий."""
        cls.CHECKPOINT_SAVE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        cls.LOGS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    @classmethod
    def print_configuration(cls):
        """Вывод текущей конфигурации."""
        print("=" * 80)
        print("КОНФИГУРАЦИЯ ОБУЧЕНИЯ")
        print("=" * 80)

        for attribute_name in dir(cls):
            if attribute_name.isupper():
                attribute_value = getattr(cls, attribute_name)
                print(f"{attribute_name}: {attribute_value}")

        print("=" * 80)


class InferenceConfiguration:
    """Конфигурация для инференса модели."""

    CHECKPOINT_PATH = Path("./checkpoints/best_model.pth")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # HIP тоже называется CUDA в Torch
    BATCH_SIZE = 32  # под мою видеокарту

    # Денормализация предсказаний
    USE_DENORMALIZATION = TrainingConfiguration.NORMALIZE_TARGETS
    CALORIES_MEAN = TrainingConfiguration.CALORIES_MEAN
    CALORIES_STD = TrainingConfiguration.CALORIES_STD
    MASS_MEAN = TrainingConfiguration.MASS_MEAN
    MASS_STD = TrainingConfiguration.MASS_STD