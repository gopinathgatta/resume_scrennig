"""
BERT Resume Scorer — HuggingFace bert-base-uncased fine-tuned on AI_Resume_Screening.csv

Architecture:
  - Pretrained: bert-base-uncased (HuggingFace Transformers)
  - Fine-tuned on dataset with two output heads:
      * decision_head  : Recruiter Decision (multi-class classifier)
      * score_head     : AI Score 0-100 (regression, regressed to 0-1 then ×100)
  - At inference time, resume+JD are encoded independently and compared via
    cosine similarity in BERT embedding space.

Training:
  - AdamW optimiser, combined CrossEntropy + MSE loss
  - Saved to bert_model/ after first run for instant reload
"""

import os
import re
import math
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizerFast, BertModel

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_SAVE_DIR = os.path.join(os.path.dirname(__file__), "bert_model")
PRETRAINED_NAME = "bert-base-uncased"

# ---------------------------------------------------------------------------
# Fine-tuned model definition
# ---------------------------------------------------------------------------

class BertResumeClassifier(nn.Module):
    """
    bert-base-uncased backbone + two fine-tuned heads:
      decision_head : multi-class classifier  (Recruiter Decision)
      score_head    : single-unit regressor   (AI Score 0-1 via sigmoid)
    """

    def __init__(self, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.bert = BertModel.from_pretrained(PRETRAINED_NAME)
        hidden = self.bert.config.hidden_size  # 768

        self.decision_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )
        self.score_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Linear(hidden // 4, 1),
            nn.Sigmoid(),
        )

    def encode(self, input_ids, attention_mask) -> torch.Tensor:
        """Return [CLS] token embedding — shape (B, 768)."""
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]

    def forward(self, input_ids, attention_mask):
        cls = self.encode(input_ids, attention_mask)
        return self.decision_head(cls), self.score_head(cls).squeeze(-1)


# ---------------------------------------------------------------------------
# Dataset wrapper
# ---------------------------------------------------------------------------

class ResumeDataset(Dataset):
    def __init__(self, encodings, decisions, scores):
        self.input_ids      = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.decisions      = torch.tensor(decisions, dtype=torch.long)
        self.scores         = torch.tensor(scores, dtype=torch.float)

    def __len__(self):
        return len(self.decisions)

    def __getitem__(self, i):
        return (
            self.input_ids[i],
            self.attention_mask[i],
            self.decisions[i],
            self.scores[i],
        )


# ---------------------------------------------------------------------------
# BertScorer — trains / loads the model, exposes get_score()
# ---------------------------------------------------------------------------

class BertScorer:
    MODEL_PATH    = os.path.join(MODEL_SAVE_DIR, "model.pt")
    META_PATH     = os.path.join(MODEL_SAVE_DIR, "meta.joblib")
    EMBS_PATH     = os.path.join(MODEL_SAVE_DIR, "dataset_embs.npy")

    # Hyper-parameters
    MAX_LEN    = 128
    EPOCHS     = 4          # BERT needs fewer epochs — starts pretrained
    BATCH_SIZE = 16
    LR         = 2e-5       # standard for BERT fine-tuning

    def __init__(self, dataset_df: pd.DataFrame):
        self.df = dataset_df
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"BERT device: {self.device}")

        self.tokenizer = BertTokenizerFast.from_pretrained(PRETRAINED_NAME)

        if self._saved_model_exists():
            print("Fine-tuned BERT model found — loading from disk...")
            self._load()
        else:
            print("Fine-tuning BERT on dataset (first-time setup)...")
            self._train_and_save()

    # ---- Persistence helpers ------------------------------------------------

    def _saved_model_exists(self) -> bool:
        return all(os.path.exists(p) for p in [
            self.MODEL_PATH, self.META_PATH, self.EMBS_PATH,
        ])

    def _load(self):
        meta = joblib.load(self.META_PATH)
        self.label_enc        = meta["label_enc"]
        self.dataset_roles    = meta["roles"]
        self.dataset_decisions= meta["decisions"]
        self.dataset_scores   = meta["scores"]
        num_classes           = len(self.label_enc)

        self.model = BertResumeClassifier(num_classes=num_classes)
        self.model.load_state_dict(
            torch.load(self.MODEL_PATH, map_location=self.device)
        )
        self.model.to(self.device).eval()

        self.dataset_embs = np.load(self.EMBS_PATH)
        print(f"BERT loaded. Dataset embeddings shape: {self.dataset_embs.shape}")

    # ---- Training -----------------------------------------------------------

    def _encode_texts(self, texts):
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.MAX_LEN,
            return_tensors="pt",
        )

    def _train_and_save(self):
        corpus    = (self.df["Skills"] + " " + self.df["Job Role"]).astype(str).tolist()
        decisions = self.df["Recruiter Decision"].astype(str).tolist()
        raw_scores= self.df["AI Score (0-100)"].astype(float).tolist()

        # Label encode
        unique_labels  = sorted(set(decisions))
        self.label_enc = {lbl: i for i, lbl in enumerate(unique_labels)}
        encoded_dec    = [self.label_enc[d] for d in decisions]
        norm_scores    = [s / 100.0 for s in raw_scores]
        num_classes    = len(unique_labels)

        # Tokenise entire corpus at once (works for datasets up to ~10k rows)
        print("Tokenising corpus...")
        encodings = self.tokenizer(
            corpus,
            padding=True,
            truncation=True,
            max_length=self.MAX_LEN,
            return_tensors="pt",
        )

        dataset = ResumeDataset(encodings, encoded_dec, norm_scores)
        loader  = DataLoader(dataset, batch_size=self.BATCH_SIZE, shuffle=True)

        self.model = BertResumeClassifier(num_classes=num_classes)
        self.model.to(self.device)

        criterion_cls = nn.CrossEntropyLoss()
        criterion_reg = nn.MSELoss()
        optimiser     = optim.AdamW(self.model.parameters(), lr=self.LR, weight_decay=1e-2)
        n_steps       = len(loader) * self.EPOCHS
        scheduler     = optim.lr_scheduler.LinearLR(
            optimiser, start_factor=1.0, end_factor=0.1, total_iters=n_steps
        )

        self.model.train()
        print(f"Fine-tuning BERT for {self.EPOCHS} epochs on {len(dataset)} samples...")
        for epoch in range(self.EPOCHS):
            total_loss = 0.0
            for ids, mask, dec, sc in loader:
                ids, mask = ids.to(self.device), mask.to(self.device)
                dec, sc   = dec.to(self.device),  sc.to(self.device)

                optimiser.zero_grad()
                logits, pred_sc = self.model(ids, mask)
                loss = 0.7 * criterion_cls(logits, dec) + 0.3 * criterion_reg(pred_sc, sc)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
                total_loss += loss.item()

            print(f"  Epoch {epoch+1}/{self.EPOCHS} — loss: {total_loss/len(loader):.4f}")

        self.model.eval()

        # Pre-compute CLS embeddings for dataset kNN
        print("Computing dataset embeddings...")
        all_embs = []
        with torch.no_grad():
            for start in range(0, len(corpus), self.BATCH_SIZE):
                batch_enc = self.tokenizer(
                    corpus[start: start + self.BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=self.MAX_LEN,
                    return_tensors="pt",
                )
                ids  = batch_enc["input_ids"].to(self.device)
                mask = batch_enc["attention_mask"].to(self.device)
                emb  = self.model.encode(ids, mask).cpu().numpy()
                all_embs.append(emb)
        self.dataset_embs = np.concatenate(all_embs, axis=0)

        self.dataset_roles     = self.df["Job Role"].astype(str).tolist()
        self.dataset_decisions = decisions
        self.dataset_scores    = raw_scores

        # Persist
        torch.save(self.model.state_dict(), self.MODEL_PATH)
        joblib.dump({
            "label_enc": self.label_enc,
            "roles":     self.dataset_roles,
            "decisions": self.dataset_decisions,
            "scores":    self.dataset_scores,
        }, self.META_PATH)
        np.save(self.EMBS_PATH, self.dataset_embs)
        print("Fine-tuned BERT saved to bert_model/")

    # ---- Scoring ------------------------------------------------------------

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        a, b = a.flatten(), b.flatten()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    def _get_embedding(self, text: str) -> np.ndarray:
        enc = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.MAX_LEN,
            return_tensors="pt",
        )
        with torch.no_grad():
            emb = self.model.encode(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            ).cpu().numpy()[0]
        return emb

    # ---- Keyword overlap helper -----------------------------------------------

    @staticmethod
    def _keyword_overlap_ratio(resume_text: str, jd_text: str) -> float:
        """
        Returns fraction of meaningful JD keywords that appear in the resume.
        This catches the case where a resume has NO relevant skills/experience.
        """
        _STOPWORDS = {
            "a", "an", "the", "and", "or", "but", "if", "is", "are", "was",
            "were", "be", "been", "being", "have", "has", "had", "do", "does",
            "did", "will", "would", "could", "should", "may", "might", "must",
            "this", "that", "these", "those", "to", "of", "in", "for", "on",
            "with", "at", "by", "from", "as", "into", "through", "it", "its",
            "we", "our", "you", "your", "he", "she", "they", "them", "their",
            "resume", "match", "role", "matched", "candidate", "hire",
            "position", "job", "looking", "seeking", "need", "needs",
        }
        def tokenize(text):
            words = re.findall(r'[a-z]{3,}', text.lower())
            return {w for w in words if w not in _STOPWORDS}

        jd_keywords   = tokenize(jd_text)
        resume_tokens = tokenize(resume_text)

        if not jd_keywords:
            return 0.5  # neutral if JD has no extractable keywords

        matched = jd_keywords & resume_tokens
        return len(matched) / len(jd_keywords)

    def get_score(self, resume_text: str, job_description: str) -> dict:
        resume_emb = self._get_embedding(resume_text)
        jd_emb     = self._get_embedding(job_description)

        # ------------------------------------------------------------------
        # JD–Resume cosine similarity in BERT space
        # BERT embeddings cluster in [0.5, 1.0], so the naive (cos+1)/2
        # formula always produces inflated values even for mismatches.
        # Fix: use raw cosine and apply a stricter normalisation with a
        # low-similarity penalty gate.
        # ------------------------------------------------------------------
        jd_cos = self._cosine(resume_emb, jd_emb)   # raw range ~[-1, 1]

        # Strict normalisation: map [0.2 .. 1.0] → [0 .. 1], clip outside
        # Scores below 0.2 cosine get 0 (very low similarity penalty gate)
        jd_norm = max(0.0, min(1.0, (jd_cos - 0.20) / 0.80))

        # Extra penalty: if cosine sim < 0.35 it's almost certainly a mismatch
        similarity_penalty = 1.0 if jd_cos >= 0.35 else (jd_cos / 0.35) ** 1.5

        # ------------------------------------------------------------------
        # Keyword overlap — catches zero-experience resumes submitted against
        # a specific role (e.g. an AI resume scored against an HR JD).
        # ------------------------------------------------------------------
        keyword_ratio = self._keyword_overlap_ratio(resume_text, job_description)

        # Model heads on the resume
        enc = self.tokenizer(
            resume_text,
            padding=True,
            truncation=True,
            max_length=self.MAX_LEN,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits, pred_score_t = self.model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            probs      = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_score = float(pred_score_t.item())   # 0-1

        # Dataset kNN (top-5) in BERT embedding space
        sims     = np.array([self._cosine(resume_emb, de) for de in self.dataset_embs])
        top_idx  = np.argsort(sims)[-5:][::-1]
        dataset_avg_score = float(np.mean([self.dataset_scores[i] for i in top_idx]))

        # Classifier prediction
        inv_label  = {v: k for k, v in self.label_enc.items()}
        pred_label = inv_label[int(np.argmax(probs))]

        # ------------------------------------------------------------------
        # Final calibrated score:
        #   40% strict JD semantic similarity  (was 50%, now normalized harder)
        #   25% keyword overlap ratio          (NEW — penalises missing skills)
        #   20% regressor head                 (model's own score prediction)
        #   15% dataset kNN average score      (neighbourhood calibration)
        # The whole thing is multiplied by similarity_penalty to crush scores
        # when embeddings are far apart.
        # ------------------------------------------------------------------
        bert_score = (
            jd_norm              * 0.40 * 100
            + keyword_ratio      * 0.25 * 100
            + pred_score         * 0.20 * 100
            + dataset_avg_score  * 0.15
        ) * similarity_penalty

        bert_score = round(max(0.0, min(100.0, bert_score)), 2)

        if bert_score >= 80:
            status = "Highly Recommended"
        elif bert_score >= 60:
            status = "Recommended"
        else:
            status = "Not Recommended"

        return {
            "bert_score":        bert_score,
            "bert_status":       status,
            "bert_decision":     pred_label,
            "bert_matched_role": self.dataset_roles[top_idx[0]],
        }
