# src/models/text_encoder.py

import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


class TextEncoder(nn.Module):
    def __init__(self, pretrained=True, grad_ckpt=False, local_files_only=True):
        super().__init__()
        self.grad_ckpt = grad_ckpt

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        )
        self.backbone = AutoModel.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        )

        if self.grad_ckpt and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.output_dim = self.backbone.config.hidden_size

    def tokenize(self, captions, max_length=96, padding=True, truncation=True, **kwargs):
        return self.tokenizer(
            captions,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt" if padding else None,
            **kwargs,
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # CLS representation
        features = outputs.last_hidden_state[:, 0, :]
        return features
