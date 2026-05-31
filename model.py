# model.py
import json
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel, pipeline
from huggingface_hub import snapshot_download

SAVE_DIR = snapshot_download(
    repo_id="meet2753/emotion-sentiment-model"
)

ASPECT_KEYWORDS = {
    "product" : ["product", "quality", "item", "build", "material", "design",
                 "size", "color", "broken", "defective", "fake", "works"],
    "service" : ["service", "support", "staff", "team", "response", "help",
                 "customer", "agent", "representative", "resolved", "ignored"],
    "pricing" : ["price", "pricing", "cost", "expensive", "cheap", "value",
                 "worth", "money", "refund", "overpriced", "affordable"],
    "delivery": ["delivery", "shipping", "arrived", "package", "late",
                 "fast", "slow", "tracking", "dispatch", "courier"],
}

def detect_aspect(text: str) -> str:
    text_lower = text.lower()
    scores = {aspect: 0 for aspect in ASPECT_KEYWORDS}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[aspect] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


class MultiTaskAnalyzer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(cfg["model_name"])
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(cfg["dropout"])

        def head(out):
            return nn.Sequential(
                nn.Linear(h, 256), nn.GELU(),
                nn.Dropout(cfg["dropout"]), nn.Linear(256, out)
            )

        self.sentiment_head = head(cfg["num_sentiment"])
        self.emotion_head   = head(cfg["num_emotion"])
        self.aspect_head    = head(cfg["num_aspect"])

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        return {
            "sentiment": self.sentiment_head(cls),
            "emotion":   self.emotion_head(cls),
            "aspect":    self.aspect_head(cls),
        }


def load_model():
    with open(f"{SAVE_DIR}/config.json") as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTaskAnalyzer(cfg)
    model.load_state_dict(
        torch.load(f"{SAVE_DIR}/model_weights.pt", map_location=device)
    )
    model.to(device)
    model.eval()

    sarcasm_detector = pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-irony",
        device=0 if torch.cuda.is_available() else -1
    )

    return {
        "model"            : model,
        "tokenizer"        : tokenizer,
        "cfg"              : cfg,
        "device"           : device,
        "sarcasm_detector" : sarcasm_detector,
    }


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@torch.no_grad()
def analyze(text: str, bundle: dict) -> dict:
    model            = bundle["model"]
    tokenizer        = bundle["tokenizer"]
    cfg              = bundle["cfg"]
    device           = bundle["device"]
    sarcasm_detector = bundle["sarcasm_detector"]
    thresholds       = cfg["emotion_thresholds"]

    cleaned = clean_text(text)

    enc = tokenizer(
        cleaned,
        max_length=cfg["max_len"],
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    logits = model(
        enc["input_ids"].to(device),
        enc["attention_mask"].to(device),
    )

    # ── Sentiment ──────────────────────────────────────────
    sent_probs = F.softmax(logits["sentiment"], dim=1).cpu().numpy()[0]
    sent_idx   = int(np.argmax(sent_probs))
    sent_label = cfg["sentiment_labels"][sent_idx]
    sent_conf  = round(float(sent_probs[sent_idx]), 3)

    # ── Sarcasm ────────────────────────────────────────────
    sarcasm_out      = sarcasm_detector(cleaned)[0]
    sarcasm_conf     = round(float(sarcasm_out["score"]), 3)
    is_sarcastic     = sarcasm_out["label"] == "irony" and sarcasm_conf > 0.7
    if is_sarcastic:
        flip       = {"positive": "negative", "negative": "positive", "neutral": "neutral"}
        sent_label = flip[sent_label]

    # ── Emotions (sigmoid — normalize for display) ─────────
    em_raw    = torch.sigmoid(logits["emotion"]).cpu().numpy()[0]   # raw sigmoid scores

    # Softmax-normalize so values sum to 1 and are visually meaningful
    em_exp    = np.exp(em_raw - em_raw.max())                        # stable softmax
    em_normed = em_exp / em_exp.sum()

    # Threshold filtering uses the original sigmoid values
    emotions = [
        {
            "label"     : cfg["emotion_labels"][i],
            "confidence": round(float(em_normed[i]), 3),
        }
        for i in range(cfg["num_emotion"])
        if em_raw[i] >= thresholds[i]
    ]
    emotions.sort(key=lambda x: x["confidence"], reverse=True)

    # emotion_probs uses normalized values for display
    emotion_probs = {
        cfg["emotion_labels"][i]: round(float(em_normed[i]), 3)
        for i in range(cfg["num_emotion"])
    }

    # ── Aspect ─────────────────────────────────────────────
    aspect = detect_aspect(cleaned)

    return {
        "text"             : text,
        "sentiment"        : {"label": sent_label, "confidence": sent_conf},
        "emotions"         : emotions,
        "emotion_probs"    : emotion_probs,
        "aspect"           : aspect,
        "sarcasm_detected" : is_sarcastic,
        "sarcasm_confidence": sarcasm_conf,
    }