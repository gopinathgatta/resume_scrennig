"""
PyTorch BiLSTM — Siamese Architecture (built fully from scratch)
================================================================
Architecture
------------
  - A shared BiLSTM encoder processes BOTH the resume text AND the
    job-description / skill prompt INDEPENDENTLY.
  - The two resulting embedding vectors are compared with cosine
    similarity in the learned embedding space.
  - Two output heads are also attached to the resume embedding:
      * decision_head : recruiter decision (multi-class)
      * score_head    : raw quality score 0-1 (sigmoid)
  - At inference the final score is a weighted blend of:
      1. BiLSTM embedding cosine similarity  (resume ↔ JD, primary signal)
      2. TF-IDF cosine similarity            (from-scratch, interpretable)
      3. BiLSTM score head output            (resume quality)
      4. Dataset k-NN average score          (calibration from training data)

Training
--------
  - Model trained on (Skills, Job Role, AI Score, Recruiter Decision)
  - Adam optimiser, combined MSE + CrossEntropy loss
  - Saved to pytorch_bilstm_data/ after first run
  - Delete pytorch_bilstm_data/ to retrain from scratch
"""

import os
import re
import math
import numpy as np
import pandas as pd
import joblib
from collections import Counter
from typing import List, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Global stopword list
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in", "out",
    "on", "off", "over", "under", "again", "further", "once", "here", "there",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing",
    # domain-level noise words
    "resume", "match", "role", "matched", "candidate", "hire", "position",
    "job", "looking", "seeking", "need", "needs", "must", "required", "require",
}

# ---------------------------------------------------------------------------
# 1. Text Preprocessing & Tokenizer (built from scratch)
# ---------------------------------------------------------------------------

def preprocess(text: str) -> List[str]:
    """Lowercase → tokenise → remove stopwords & short tokens."""
    words = re.findall(r'\w+', str(text).lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


class Tokenizer:
    """Vocabulary-based word tokenizer built from scratch (no external lib)."""

    def __init__(self, max_vocab: int = 15000, max_len: int = 150):
        self.max_vocab = max_vocab
        self.max_len   = max_len
        self.word2idx  = {"<PAD>": 0, "<UNK>": 1}
        self.vocab_size = 2

    def fit(self, corpus: List[str]):
        counter: Counter = Counter()
        for text in corpus:
            counter.update(preprocess(text))
        for word, _ in counter.most_common(self.max_vocab - 2):
            if word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.vocab_size += 1

    def encode(self, text: str) -> List[int]:
        tokens = preprocess(text)
        seq = [self.word2idx.get(t, 1) for t in tokens]
        # Truncate / pad to fixed length
        if len(seq) >= self.max_len:
            return seq[:self.max_len]
        return seq + [0] * (self.max_len - len(seq))


# ---------------------------------------------------------------------------
# 2. From-Scratch TF-IDF Cosine Similarity
#    (no sklearn — pure Python / numpy)
# ---------------------------------------------------------------------------

class TFIDFSimilarity:
    """
    Minimal TF-IDF engine built entirely from scratch.
    Fitted on the training corpus so IDF weights reflect domain vocabulary.
    Used at inference to produce an interpretable similarity score between
    a resume and any job-description / skill prompt.
    """

    def __init__(self):
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0

    def fit(self, corpus: List[str]):
        self.n_docs = len(corpus)
        df: Counter = Counter()
        for text in corpus:
            unique_words = set(preprocess(text))
            df.update(unique_words)
        # Smooth IDF: log((N + 1) / (df + 1)) + 1
        self.idf = {
            w: math.log((self.n_docs + 1) / (freq + 1)) + 1.0
            for w, freq in df.items()
        }

    def _tfidf_vector(self, text: str) -> Dict[str, float]:
        tokens = preprocess(text)
        if not tokens:
            return {}
        tf: Counter = Counter(tokens)
        total = len(tokens)
        vec: Dict[str, float] = {}
        for word, count in tf.items():
            idf = self.idf.get(word, math.log((self.n_docs + 1) / 1) + 1.0)
            vec[word] = (count / total) * idf
        return vec

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        """Returns cosine similarity in [0, 1] between two texts."""
        vec_a = self._tfidf_vector(text_a)
        vec_b = self._tfidf_vector(text_b)
        if not vec_a or not vec_b:
            return 0.0
        # Intersection dot product
        common = set(vec_a) & set(vec_b)
        dot = sum(vec_a[w] * vec_b[w] for w in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))


# ---------------------------------------------------------------------------
# 3. Siamese BiLSTM Model (PyTorch)
# ---------------------------------------------------------------------------

class SiameseBiLSTM(nn.Module):
    """
    Shared-weight BiLSTM encoder used in Siamese mode:
      - encode(x)  → embedding vector for any text sequence
      - forward(x) → (score_pred, decision_logits) from the resume embedding

    At inference we call encode() on BOTH resume and JD, compute cosine
    similarity, and blend with the score head output.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 96, num_classes: int = 3):
        super().__init__()

        # Shared embedding + BiLSTM encoder
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,             # 2-layer for better representation
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        enc_dim = hidden_dim * 2      # bidirectional → 2 × hidden

        # Projection head: maps BiLSTM output → compact embedding space
        self.proj = nn.Sequential(
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(enc_dim, hidden_dim),
        )

        # Resume-specific output heads
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),             # output 0-1 (×100 at inference)
        )
        self.decision_head = nn.Linear(hidden_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of token-id sequences → L2-normalised embedding vectors.
        Shape: (batch, hidden_dim)
        """
        emb = self.embedding(x)                               # (B, L, E)
        _, (hn, _) = self.bilstm(emb)                        # hn: (4, B, H)
        # Concatenate last-layer fwd & bwd hidden states
        fwd = hn[-2]                                          # (B, H)
        bwd = hn[-1]                                          # (B, H)
        h = torch.cat([fwd, bwd], dim=1)                     # (B, 2H)
        proj = self.proj(h)                                   # (B, hidden_dim)
        # L2-normalise for cosine similarity
        return nn.functional.normalize(proj, p=2, dim=1)

    def forward(self, x: torch.Tensor):
        """
        Returns (score_pred [0,1 scaled], decision_logits) for the resume.
        """
        emb_vec = self.encode(x)
        return self.score_head(emb_vec).squeeze(-1), self.decision_head(emb_vec)


# ---------------------------------------------------------------------------
# 4. PyTorch Dataset
# ---------------------------------------------------------------------------

class ResumePairDataset(Dataset):
    """
    Each sample: (resume_seq, jd_seq, normalized_score, decision_label)
    """
    def __init__(self, resume_seqs, jd_seqs, scores, decisions):
        self.R  = torch.tensor(resume_seqs, dtype=torch.long)
        self.J  = torch.tensor(jd_seqs,    dtype=torch.long)
        self.S  = torch.tensor(scores,      dtype=torch.float32)
        self.D  = torch.tensor(decisions,   dtype=torch.long)

    def __len__(self):
        return len(self.R)

    def __getitem__(self, i):
        return self.R[i], self.J[i], self.S[i], self.D[i]


# ---------------------------------------------------------------------------
# 5. Main Scorer Engine
# ---------------------------------------------------------------------------

SAVE_DIR = os.path.join(os.path.dirname(__file__), "pytorch_bilstm_data")


class EndToEndBiLSTMScorer:
    """
    Drop-in replacement for the previous scorer.
    Exposes: get_score(resume_text, job_description) -> dict
    """

    EPOCHS     = 20
    BATCH_SIZE = 32
    LR         = 1e-3

    def __init__(self, dataset_df: pd.DataFrame, max_seq_len: int = 150):
        self.df          = dataset_df
        self.max_seq_len = max_seq_len
        os.makedirs(SAVE_DIR, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"BiLSTM device: {self.device}")

        self.tokenizer  = Tokenizer(max_vocab=15000, max_len=max_seq_len)
        self.tfidf      = TFIDFSimilarity()
        self.model_path = os.path.join(SAVE_DIR, "bilstm.pt")
        self.meta_path  = os.path.join(SAVE_DIR, "meta.joblib")

        if self._exists():
            print("Siamese BiLSTM found on disk — loading...")
            self._load()
        else:
            print("No saved model found — training Siamese BiLSTM from scratch...")
            self._train()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _exists(self) -> bool:
        return os.path.exists(self.model_path) and os.path.exists(self.meta_path)

    def _save(self):
        torch.save(self.model.state_dict(), self.model_path)
        joblib.dump({
            "word2idx":        self.tokenizer.word2idx,
            "vocab_size":      self.tokenizer.vocab_size,
            "label_enc":       self.label_enc,
            "dataset_roles":   self.dataset_roles,
            "dataset_skills":  self.dataset_skills,
            "dataset_scores":  self.dataset_scores,
            "tfidf_idf":       self.tfidf.idf,
            "tfidf_n_docs":    self.tfidf.n_docs,
        }, self.meta_path)
        print("Siamese BiLSTM saved to pytorch_bilstm_data/")

    def _load(self):
        meta = joblib.load(self.meta_path)
        self.tokenizer.word2idx  = meta["word2idx"]
        self.tokenizer.vocab_size = meta["vocab_size"]
        self.label_enc            = meta["label_enc"]
        self.idx_to_label         = {v: k for k, v in self.label_enc.items()}
        self.dataset_roles        = meta["dataset_roles"]
        self.dataset_skills       = meta["dataset_skills"]
        self.dataset_scores       = meta["dataset_scores"]
        self.tfidf.idf            = meta["tfidf_idf"]
        self.tfidf.n_docs         = meta["tfidf_n_docs"]

        num_classes = len(self.label_enc)
        self.model = SiameseBiLSTM(
            vocab_size=self.tokenizer.vocab_size,
            num_classes=num_classes,
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(self.model_path, map_location=self.device)
        )
        self.model.eval()
        print(f"Siamese BiLSTM loaded. Vocab={self.tokenizer.vocab_size}, Classes={num_classes}")

    # ------------------------------------------------------------------
    # Training (from scratch)
    # ------------------------------------------------------------------

    def _train(self):
        skills_col    = self.df["Skills"].astype(str).tolist()
        roles_col     = self.df["Job Role"].astype(str).tolist()
        decisions_col = self.df["Recruiter Decision"].astype(str).tolist()
        scores_col    = self.df["AI Score (0-100)"].astype(float).tolist()

        self.dataset_roles  = roles_col
        self.dataset_skills = skills_col
        self.dataset_scores = scores_col

        # Fit TF-IDF on the entire corpus (skills + roles combined)
        full_corpus = [s + " " + r for s, r in zip(skills_col, roles_col)]
        self.tfidf.fit(full_corpus)

        # Fit tokenizer on full corpus
        self.tokenizer.fit(full_corpus)

        # Encode: resumes = skills, JDs = roles (training signal)
        resume_seqs = [self.tokenizer.encode(s) for s in skills_col]
        jd_seqs     = [self.tokenizer.encode(r) for r in roles_col]

        # Label encode decisions
        unique_labels   = sorted(set(decisions_col))
        self.label_enc  = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.idx_to_label = {i: lbl for lbl, i in self.label_enc.items()}
        decisions_enc   = [self.label_enc[d] for d in decisions_col]

        # Normalise scores to [0, 1] for the score head
        norm_scores = [s / 100.0 for s in scores_col]

        num_classes = len(self.label_enc)
        self.model = SiameseBiLSTM(
            vocab_size=self.tokenizer.vocab_size,
            num_classes=num_classes,
        ).to(self.device)

        dataset = ResumePairDataset(resume_seqs, jd_seqs, norm_scores, decisions_enc)
        loader  = DataLoader(dataset, batch_size=self.BATCH_SIZE, shuffle=True)

        optimizer        = optim.Adam(self.model.parameters(), lr=self.LR)
        scheduler        = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.EPOCHS)
        criterion_score  = nn.MSELoss()
        criterion_dec    = nn.CrossEntropyLoss()

        print(f"Training Siamese BiLSTM for {self.EPOCHS} epochs on {len(dataset)} samples...")
        self.model.train()

        for epoch in range(self.EPOCHS):
            total_loss = 0.0
            for r_seq, j_seq, sc, dec in loader:
                r_seq = r_seq.to(self.device)
                j_seq = j_seq.to(self.device)
                sc    = sc.to(self.device)
                dec   = dec.to(self.device)

                optimizer.zero_grad()

                # Encode BOTH texts through the shared BiLSTM
                r_emb = self.model.encode(r_seq)   # (B, hidden_dim)
                j_emb = self.model.encode(j_seq)   # (B, hidden_dim)

                # Siamese cosine similarity loss:
                # High score → embeddings should be CLOSE
                cos_sim = (r_emb * j_emb).sum(dim=1)     # dot of L2-normalised = cosine
                # Target similarity: map score 0→0, 100→1
                sim_loss = criterion_score(cos_sim, sc)

                # Resume heads (score & decision)
                score_pred, dec_logits = self.model(r_seq)
                score_loss = criterion_score(score_pred, sc)
                dec_loss   = criterion_dec(dec_logits, dec)

                # Combined loss: siamese alignment + score regression + decision clf
                loss = 0.40 * sim_loss + 0.30 * score_loss + 0.30 * dec_loss
                loss.backward()

                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            avg = total_loss / len(loader)
            print(f"  Epoch {epoch+1:02d}/{self.EPOCHS} — loss: {avg:.4f}")

        self.model.eval()
        self._save()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two 1-D numpy arrays."""
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    def _embed(self, text: str) -> np.ndarray:
        """Get BiLSTM embedding for a single text string."""
        seq = self.tokenizer.encode(text)
        t   = torch.tensor([seq], dtype=torch.long).to(self.device)
        with torch.no_grad():
            emb = self.model.encode(t)
        return emb.cpu().numpy()[0]

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def get_score(self, resume_text: str, job_description: str) -> dict:
        """
        Evaluate how well the resume matches the given job description / skill prompt.

        Scoring pipeline (all from scratch — no external NLP libraries):
        ─────────────────────────────────────────────────────────────────
        A) Siamese BiLSTM cosine similarity  [resume emb ↔ JD emb]
           Measures learned semantic alignment between the two texts.

        B) TF-IDF cosine similarity          [from-scratch, pure Python]
           Interpretable lexical overlap weighted by corpus IDF.
           Directly catches "no HR keywords in an AI resume" cases.

        C) BiLSTM score head                 [resume quality signal]
           The model's own quality regression for the resume text.

        D) Dataset k-NN calibration          [neighbourhood score avg]
           Average score of the 5 most similar resumes in training data.

        Final = weighted blend, with a hard similarity gate that zeroes
        out mismatched pairs before giving a recommendation.
        """

        # ------------------------------------------------------------------
        # A. Siamese BiLSTM cosine similarity (learned embedding space)
        # ------------------------------------------------------------------
        r_emb = self._embed(resume_text)
        j_emb = self._embed(job_description)
        bilstm_cos = self._cosine_np(r_emb, j_emb)   # range: [-1, 1] in theory, ~[0,1] after training

        # Strict normalisation: map [0.1 .. 1.0] → [0 .. 1]
        bilstm_sim_norm = max(0.0, min(1.0, (bilstm_cos - 0.10) / 0.90))

        # Hard penalty gate: cosine < 0.25 → almost certain mismatch
        sim_penalty = 1.0 if bilstm_cos >= 0.25 else (bilstm_cos / 0.25) ** 2.0

        # ------------------------------------------------------------------
        # B. TF-IDF cosine similarity (from scratch)
        # ------------------------------------------------------------------
        tfidf_sim = self.tfidf.cosine_similarity(resume_text, job_description)

        # ------------------------------------------------------------------
        # C. BiLSTM score head on the resume
        # ------------------------------------------------------------------
        seq = self.tokenizer.encode(resume_text)
        t   = torch.tensor([seq], dtype=torch.long).to(self.device)
        with torch.no_grad():
            score_t, dec_logits = self.model(t)
            raw_score = float(score_t[0].item())          # 0-1
            probs     = torch.softmax(dec_logits, dim=-1).cpu().numpy()[0]

        # ------------------------------------------------------------------
        # D. Dataset k-NN calibration (top-5 nearest resumes by BiLSTM emb)
        # ------------------------------------------------------------------
        # Build dataset embeddings on-the-fly for k-NN (cached in RAM via
        # _dataset_embs property computed lazily below)
        dataset_embs   = self._get_dataset_embs()
        sims           = np.array([self._cosine_np(r_emb, de) for de in dataset_embs])
        top_idx        = np.argsort(sims)[-5:][::-1]
        knn_avg_score  = float(np.mean([self.dataset_scores[i] for i in top_idx]))

        # Predicted label from decision head
        inv_label  = self.idx_to_label
        pred_label = inv_label[int(np.argmax(probs))]

        # ------------------------------------------------------------------
        # Weighted blend:
        #   35% — BiLSTM semantic similarity (primary, learned)
        #   30% — TF-IDF cosine             (interpretable lexical match)
        #   20% — BiLSTM score head         (resume quality)
        #   15% — k-NN neighbourhood avg    (calibration)
        # Entire result × sim_penalty to crush cross-role mismatches.
        # ------------------------------------------------------------------
        blended = (
            bilstm_sim_norm * 0.35 * 100
            + tfidf_sim     * 0.30 * 100
            + raw_score     * 0.20 * 100
            + knn_avg_score * 0.15
        ) * sim_penalty

        final_score = round(max(0.0, min(100.0, blended)), 2)

        if final_score >= 80:
            status = "Highly Recommended"
        elif final_score >= 60:
            status = "Recommended"
        else:
            status = "Not Recommended"

        return {
            "score":    final_score,
            "decision": pred_label,
            "status":   status,
        }

    # ------------------------------------------------------------------
    # Lazy cache for dataset embeddings (computed once per session)
    # ------------------------------------------------------------------

    _dataset_embs_cache: np.ndarray = None

    def _get_dataset_embs(self) -> np.ndarray:
        """
        Compute BiLSTM embeddings for all training-set skills on first call,
        then cache in memory for the remainder of the session.
        """
        if self._dataset_embs_cache is not None:
            return self._dataset_embs_cache

        print("Computing dataset embeddings for k-NN (one-time setup)...")
        embs = []
        batch = 64
        seqs  = [self.tokenizer.encode(s) for s in self.dataset_skills]
        for start in range(0, len(seqs), batch):
            chunk = seqs[start: start + batch]
            t     = torch.tensor(chunk, dtype=torch.long).to(self.device)
            with torch.no_grad():
                e = self.model.encode(t).cpu().numpy()
            embs.append(e)
        self._dataset_embs_cache = np.concatenate(embs, axis=0)
        print(f"Dataset embeddings ready: shape = {self._dataset_embs_cache.shape}")
        return self._dataset_embs_cache
