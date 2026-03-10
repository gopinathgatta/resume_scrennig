import os
import shutil
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import PyPDF2
import docx
from pytorch_bilstm import EndToEndBiLSTMScorer

app = FastAPI()

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
DATASET_PATH = "../project/data/dataset/AI_Resume_Screening.csv"

if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# Initialize NLP engine
bilstm_scorer = None

# Initialize BERT engine (may be None if dependencies missing)
bert_scorer = None

# Load dataset and fit NLP engine
def initialize_nlp():
    global bilstm_scorer
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        bilstm_scorer = EndToEndBiLSTMScorer(df)
        print("End-to-End PyTorch BiLSTM Engine initialized.")
    else:
        print(f"Warning: Dataset not found at {DATASET_PATH}")

def initialize_bert():
    global bert_scorer
    try:
        from bert_engine import BertScorer
        if os.path.exists(DATASET_PATH):
            df = pd.read_csv(DATASET_PATH)
            bert_scorer = BertScorer(df)
            print("BERT Engine initialized successfully.")
        else:
            print(f"Warning: Dataset not found at {DATASET_PATH}. BERT engine skipped.")
    except Exception as e:
        print(f"Warning: BERT engine initialization failed: {e}")
        print("The /score_compare endpoint will return null BERT scores.")
        bert_scorer = None

initialize_nlp()
initialize_bert()

def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text()
    return text

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs])

@app.post("/upload")
async def upload_resume(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    text = ""
    if file.filename.endswith(".pdf"):
        text = extract_text_from_pdf(file_path)
    elif file.filename.endswith(".docx"):
        text = extract_text_from_docx(file_path)
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
            
    return {"filename": file.filename, "text": text}

@app.post("/score")
async def calculate_score(resume_text: str = Form(...), job_description: str = Form(...)):
    """Legacy BiLSTM-only scoring endpoint."""
    decision_info = "Unknown"
    
    if bilstm_scorer:
        result = bilstm_scorer.get_score(resume_text, job_description)
        ai_score = result["score"]
        decision_info = result["decision"]
        status = result["status"]
    else:
        ai_score = 0.0
        status = "Not Recommended"
        
    return {
        "ai_score": ai_score,
        "status": status,
        "summary": f"BiLSTM Decision: {decision_info}",
    }

@app.post("/score_compare")
async def compare_scores(resume_text: str = Form(...), job_description: str = Form(...)):
    """
    Returns scores from BOTH BiLSTM and BERT models in one response.
    The matched_role is computed ONCE from the job description (shared across models).
    Only scores, statuses, and recruiter decisions differ per model.
    """
    # ---------------------------------------------------------------
    # Step 1: Find the matched role from BERT or Fallback
    # ---------------------------------------------------------------
    shared_matched_role = "Unknown"
    
    # ---------------------------------------------------------------
    # Step 2: BiLSTM scoring
    # ---------------------------------------------------------------
    bilstm_score = 0.0
    bilstm_status = "Not Recommended"
    bilstm_decision = "Unknown"

    if bilstm_scorer:
        result = bilstm_scorer.get_score(resume_text, job_description)
        bilstm_score = result["score"]
        bilstm_decision = result["decision"]
        bilstm_status = result["status"]

    # ---------------------------------------------------------------
    # Step 3: BERT scoring
    # ---------------------------------------------------------------
    bert_score = None
    bert_status = None
    bert_decision = None

    if bert_scorer:
        try:
            bert_result = bert_scorer.get_score(resume_text, job_description)
            bert_score = bert_result["bert_score"]
            bert_status = bert_result["bert_status"]
            bert_decision = bert_result["bert_decision"]
            shared_matched_role = bert_result["bert_matched_role"]
        except Exception as e:
            print(f"BERT scoring error: {e}")

    # ---------------------------------------------------------------
    # Step 4: Ensemble scoring (Late Fusion)
    # ---------------------------------------------------------------
    ensemble_score = None
    ensemble_status = None
    ensemble_decision = None

    if bert_score is not None and bilstm_score is not None:
        # Weighted average: 60% BERT, 40% BiLSTM (since BERT is generally more robust)
        ensemble_score = round((bert_score * 0.60) + (bilstm_score * 0.40), 2)
        
        if ensemble_score >= 80:
            ensemble_status = "Highly Recommended"
        elif ensemble_score >= 60:
            ensemble_status = "Recommended"
        else:
            ensemble_status = "Not Recommended"
            
        # Decision Logic: If they agree, use it. If they disagree, trust BERT.
        if bert_decision == bilstm_decision:
            ensemble_decision = bert_decision
        else:
            # You could also trust the one with the higher score, or just default to BERT
            ensemble_decision = bert_decision

    return {
        # Both models share the same matched role (derived from the job description)
        "matched_role": shared_matched_role,
        # BiLSTM
        "bilstm_score": bilstm_score,
        "bilstm_status": bilstm_status,
        "bilstm_decision": bilstm_decision,
        # BERT
        "bert_score": bert_score,
        "bert_status": bert_status,
        "bert_decision": bert_decision,
        # Ensemble
        "ensemble_score": ensemble_score,
        "ensemble_status": ensemble_status,
        "ensemble_decision": ensemble_decision,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
