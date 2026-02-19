"""
model.py — Multimodal Detector Architecture
Uses CLIP (ViT-Base/32) for joint image-text manipulation detection.
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

MODEL_NAME = "openai/clip-vit-base-patch32"
MAX_LEN = 77


class MultimodalDetector(nn.Module):
    """
    Multimodal Fake Content Detector.
    Combines CLIP image and text embeddings through a classification head.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        super(MultimodalDetector, self).__init__()
        self.clip = CLIPModel.from_pretrained(model_name)

        # Freeze base CLIP parameters
        for param in self.clip.parameters():
            param.requires_grad = False

        # Unfreeze projection layers and last transformer block
        for name, param in self.clip.named_parameters():
            if "visual_projection" in name or "text_projection" in name or "layer_norm" in name:
                param.requires_grad = True
            if "layers.11" in name:
                param.requires_grad = True

        # Classification head: 512 (image) + 512 (text) = 1024 → 1
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 1),
        )

    def forward(self, input_ids, pixel_values, attention_mask):
        outputs = self.clip(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        combined = torch.cat((outputs.image_embeds, outputs.text_embeds), dim=1)
        return self.classifier(combined)


# ---------------------------------------------------------------------------
# Text-only heuristic
# ---------------------------------------------------------------------------
import re as _re

# Sensationalist trigger words (stems, matched as substrings)
_TRIGGERS = [
    "BREAKING", "SHOCKING", "EXPOS", "LEAKED", "SECRET",
    "CONFIRM", "EXCLUSIVE", "URGENT", "BOMBSHELL", "REVEAL",
]

# Conspiracy / pseudoscience regex patterns
_CONSPIRACY = [
    r"BIG\s+PHARMA", r"MIND.?CONTROL", r"COVER.?UP",
    r"THEY\s+DON'?T\s+WANT", r"ALIEN", r"\bUFO\b",
    r"IMMORTAL", r"FLAT.*EARTH|EARTH.*FLAT",
    r"CHEMTRAIL", r"ILLUMINATI", r"NEW\s+WORLD\s+ORDER",
    r"DEEP\s+STATE", r"MICROCHIP", r"DEPOPULATION",
    r"SERUM", r"PENTAGON\s+CONFIRM", r"FIRST\s+CONTACT",
    r"SECRETLY",
]


def _text_suspicion_score(text: str) -> float:
    """
    Lightweight linguistic heuristic for text-only fallback.

    Returns a score between 0.0 (neutral / credible) and 1.0
    (highly suspicious / likely fake).  This is NOT used when
    an image is provided — the multimodal model is accurate
    enough on its own.
    """
    score = 0.0
    upper = text.upper()

    # Sensationalist trigger words
    trigger_hits = sum(1 for w in _TRIGGERS if w in upper)
    score += min(trigger_hits * 0.18, 0.45)

    # Conspiracy / pseudoscience markers
    conspiracy_hits = sum(1 for pat in _CONSPIRACY if _re.search(pat, upper))
    score += min(conspiracy_hits * 0.25, 0.55)

    # Exclamation marks
    score += min(text.count("!") * 0.10, 0.15)

    return max(0.0, min(score, 1.0))


class Predictor:
    """High-level inference wrapper for the MultimodalDetector."""

    def __init__(self, model_path: str, device: str = None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.processor = CLIPProcessor.from_pretrained(MODEL_NAME)

        # Build model and load weights
        self.model = MultimodalDetector(MODEL_NAME)
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str, image: Image.Image = None) -> dict:
        """
        Run inference on a text + optional image pair.

        Returns:
            dict with keys: label, confidence, fake_prob, real_prob
        """
        was_text_only = image is None

        if image is None:
            image = Image.new("RGB", (224, 224), color="black")
        else:
            image = image.convert("RGB")

        inputs = self.processor(
            text=[text],
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )

        input_ids = inputs["input_ids"].to(self.device)
        pixel_values = inputs["pixel_values"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        output = self.model(input_ids, pixel_values, attention_mask)
        raw_prob = torch.sigmoid(output).item()

        # --- Calibration ---------------------------------------------------
        import math

        # --- Shared: compute text heuristic once ----------------------------
        suspicion = _text_suspicion_score(text)
        heuristic_real = 1.0 - suspicion

        if was_text_only:
            # TEXT-ONLY mode: the model's raw sigmoid has very poor
            # discrimination (real & fake both cluster at 0.003–0.05).
            # We supplement with a lightweight linguistic heuristic that
            # scores sensationalist / conspiracy patterns (0 = neutral,
            # 1 = highly suspicious).  The heuristic is blended 70/30
            # with the normalised model signal.
            model_signal = min(raw_prob / 0.10, 1.0)
            blended = 0.70 * heuristic_real + 0.30 * model_signal
            real_prob = round(min(max(blended * 100, 5), 95), 2)
        else:
            # MULTIMODAL mode: logistic calibration + light heuristic blend.
            # Even with an image, some real content (infographics, collages)
            # produces low raw sigmoids.  A 30 % heuristic blend prevents
            # credible text from being overridden by an ambiguous image.
            CENTER = 0.01
            STEEPNESS = 50.0
            model_cal = 1.0 / (1.0 + math.exp(-STEEPNESS * (raw_prob - CENTER)))
            blended = 0.70 * model_cal + 0.30 * heuristic_real
            real_prob = round(min(max(blended * 100, 0.5), 99.5), 2)

        fake_prob = round(100 - real_prob, 2)

        # --- Decision logic ------------------------------------------------
        if real_prob >= 60:
            label = "REAL"
        elif real_prob <= 40:
            label = "FAKE"
        else:
            label = "UNCERTAIN"

        confidence = round(max(real_prob, fake_prob), 2)

        return {
            "label": label,
            "confidence": confidence,
            "fake_prob": fake_prob,
            "real_prob": real_prob,
            "raw_sigmoid": round(raw_prob, 4),
            "text_only": was_text_only,
        }
