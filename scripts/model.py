import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from typing import Dict, Tuple


class CaloriesCLIPModel(nn.Module):
    """
    Модель на основе CLIP для предсказания калорийности и массы блюда.

    Использует предобученный CLIP для извлечения мультимодальных признаков
    из изображения и текстового описания ингредиентов, после чего
    регрессионные головы предсказывают калорийность и массу.
    """

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        freeze_clip_encoder: bool = False,
        hidden_dimension_size: int = 512,
        dropout_probability: float = 0.3,
    ):
        """
        Инициализация модели.

        Args:
            clip_model_name: Название предобученной CLIP модели из HuggingFace
            freeze_clip_encoder: Заморозить ли веса CLIP энкодера
            hidden_dimension_size: Размер скрытого слоя в регрессионных головах
            dropout_probability: Вероятность dropout для регуляризации
        """
        super(CaloriesCLIPModel, self).__init__()

        # Загрузка предобученной CLIP модели
        self.clip_base_model = CLIPModel.from_pretrained(clip_model_name)
        self.clip_embedding_dimension = self.clip_base_model.projection_dim

        # Опциональная заморозка весов CLIP энкодера
        if freeze_clip_encoder:
            for parameter in self.clip_base_model.parameters():
                parameter.requires_grad = False

        # Регрессионная голова для предсказания калорийности
        self.calories_regression_head = nn.Sequential(
            nn.Linear(self.clip_embedding_dimension, hidden_dimension_size),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dimension_size, hidden_dimension_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dimension_size // 2, 1)
        )

        # Регрессионная голова для предсказания массы
        self.mass_regression_head = nn.Sequential(
            nn.Linear(self.clip_embedding_dimension, hidden_dimension_size),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dimension_size, hidden_dimension_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(hidden_dimension_size // 2, 1)
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Прямой проход модели.

        Args:
            pixel_values: Тензор изображений [batch_size, 3, 224, 224]
            input_ids: Токенизированный текст [batch_size, seq_len]
            attention_mask: Маска внимания для текста [batch_size, seq_len]

        Returns:
            Словарь с предсказанными калориями и массой
        """
        # Получение эмбеддингов из CLIP
        clip_outputs = self.clip_base_model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # Объединение image и text эмбеддингов
        image_embeddings = clip_outputs.image_embeds  # [batch_size, projection_dim]
        text_embeddings = clip_outputs.text_embeds    # [batch_size, projection_dim]

        # Мультимодальное представление (среднее между image и text эмбеддингами)
        multimodal_embeddings = (image_embeddings + text_embeddings) / 2

        # Предсказание калорийности и массы
        predicted_calories = self.calories_regression_head(multimodal_embeddings).squeeze(-1)
        predicted_mass = self.mass_regression_head(multimodal_embeddings).squeeze(-1)

        return {
            'predicted_calories': predicted_calories,
            'predicted_mass': predicted_mass,
            'image_embeddings': image_embeddings,
            'text_embeddings': text_embeddings,
            'multimodal_embeddings': multimodal_embeddings
        }


class CaloriesCLIPWithContrastiveLoss(nn.Module):
    """
    Расширенная версия модели с дополнительным контрастивным обучением.

    Добавляет контрастивную потерю для лучшего выравнивания
    изображений и текстовых описаний в едином пространстве признаков.
    """

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        freeze_clip_encoder: bool = False,
        hidden_dimension_size: int = 512,
        dropout_probability: float = 0.3,
        temperature_for_contrastive_loss: float = 0.07,
    ):
        super(CaloriesCLIPWithContrastiveLoss, self).__init__()

        self.base_calories_model = CaloriesCLIPModel(
            clip_model_name=clip_model_name,
            freeze_clip_encoder=freeze_clip_encoder,
            hidden_dimension_size=hidden_dimension_size,
            dropout_probability=dropout_probability
        )

        self.temperature_for_contrastive_loss = temperature_for_contrastive_loss

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Прямой проход с возвратом всех необходимых выходов."""
        return self.base_calories_model(pixel_values, input_ids, attention_mask)

    def compute_contrastive_loss(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Вычисление контрастивной потери (как в оригинальном CLIP).

        Args:
            image_embeddings: Эмбеддинги изображений [batch_size, dim]
            text_embeddings: Эмбеддинги текста [batch_size, dim]

        Returns:
            Значение контрастивной потери
        """
        # Нормализация эмбеддингов
        image_embeddings_normalized = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)
        text_embeddings_normalized = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)

        # Вычисление матрицы схожести
        logits_per_image = (image_embeddings_normalized @ text_embeddings_normalized.T) / self.temperature_for_contrastive_loss
        logits_per_text = logits_per_image.T

        # Целевые метки (диагональные элементы)
        batch_size = image_embeddings.shape[0]
        target_labels = torch.arange(batch_size, device=image_embeddings.device)

        # Двусторонняя cross-entropy потеря
        loss_image_to_text = nn.functional.cross_entropy(logits_per_image, target_labels)
        loss_text_to_image = nn.functional.cross_entropy(logits_per_text, target_labels)

        contrastive_loss = (loss_image_to_text + loss_text_to_image) / 2

        return contrastive_loss