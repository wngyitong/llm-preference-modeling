from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForSequenceClassification


class TransformerFeatureFusionClassifier(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        num_features: int,
        num_labels: int = 3,
        dropout: float = 0.1,
        use_lora: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden_size = self.encoder.config.hidden_size
        self.num_features = num_features

        if use_lora:
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise ImportError("Install peft to use LoRA: pip install peft") from exc
            if lora_target_modules is None:
                lora_target_modules = ["query_proj", "value_proj"]
            peft_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, peft_config)

        self.dropout = nn.Dropout(dropout)
        self.feature_mlp = nn.Sequential(
            nn.LayerNorm(num_features),
            nn.Linear(num_features, min(64, max(8, num_features * 2))),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        feature_hidden = min(64, max(8, num_features * 2))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size + feature_hidden, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )

    def gradient_checkpointing_enable(self):
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, features=None, labels=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        hidden = outputs.last_hidden_state
        pooled = hidden[:, 0]
        pooled = self.dropout(pooled)
        if features is None:
            raise ValueError("features must be provided for TransformerFeatureFusionClassifier")
        f = self.feature_mlp(features)
        logits = self.classifier(torch.cat([pooled, f], dim=-1))
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits}


class LoraLLMSequenceClassifier(nn.Module):
    """Template for small decoder/backbone LLM sequence classification.

    This model does not use extra numeric features. It is intended as an
    optional diversity model for ensembling with DeBERTa.
    """

    def __init__(
        self,
        model_name_or_path: str,
        num_labels: int = 3,
        load_in_4bit: bool = False,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        kwargs = {"num_labels": num_labels}
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError("Install bitsandbytes/transformers with 4-bit support.") from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            kwargs["device_map"] = "auto"
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path, **kwargs)
        if getattr(self.model.config, "pad_token_id", None) is None:
            self.model.config.pad_token_id = getattr(self.model.config, "eos_token_id", None)

        try:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ImportError("Install peft to use LLM LoRA: pip install peft") from exc

        if load_in_4bit:
            self.model = prepare_model_for_kbit_training(self.model)
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(self.model, peft_config)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.model(**kwargs)
        return {"loss": outputs.loss, "logits": outputs.logits}
