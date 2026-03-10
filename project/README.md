# AI Resume Screening System

A full-stack AI-powered web application that analyzes and ranks resumes against job descriptions using advanced natural language processing and custom "from scratch" scoring techniques.

## Overview

This system computes an **AI Score** (0-100%) representing how well a resume matches a given job description. It uses a custom-built PyTorch BiLSTM deep learning model from scratch, alongside a fine-tuned Hugging Face BERT model to evaluate and rank candidate resumes based on previous recruiter decisions.

## Features

- **Multi-Resume Upload**: Upload multiple resumes at once (PDF, DOCX, TXT formats)
- **Local Storage**: Resumes are saved locally to the backend server
- **"From Scratch" Deep Learning**: End-to-end BiLSTM built entirely from scratch in PyTorch
- **BERT Comparison**: Simultaneously evaluates resumes using a fine-tuned Hugging Face BERT model
- **Smart Ranking**: Automatically ranks candidates from highest to lowest score
- **Status Classification**:
  - 80%+ → Highly Recommended
  - 60-79% → Recommended
  - Below 60% → Not Recommended
- **Real-time Processing**: See results immediately after analysis
- **Beautiful UI**: Clean, modern interface with Tailwind CSS

## Tech Stack

### Frontend
- React 18 with TypeScript
- Tailwind CSS for styling
- Lucide React for icons
- Vite for bundling

### Backend
- FastAPI (Python)
- Local file storage for resumes
- PyTorch (for BiLSTM and deep learning models)
- Hugging Face Transformers (for BERT evaluation)

### AI/NLP (From Scratch & Pretrained)
- **BiLSTM (From Scratch)**: Custom Tokenizer, Embedding, and Bidirectional LSTM layers trained on recruiter dataset.
- **BERT Model**: Custom Classification & Regression heads added to `bert-base-uncased` and fine-tuned.

## Setup Instructions

### Prerequisites
- Node.js 18+
- Python 3.10+

### Installation

1. **Backend**:
```bash
cd backend
pip install -r requirements.txt
python main.py
```

2. **Frontend**:
```bash
cd project
npm install
npm run dev
```

## How It Works

1. **Text Extraction**: Resume content is extracted using PyPDF2 and python-docx.
2. **Local Saving**: Files are saved to the `backend/uploads/` directory.
3. **Preprocessing**: Text is cleaned, lowercased, and combined with the Job Description.
4. **Tokenization & Padding**: Custom tokenizer aligns text to a continuous padded sequence of indices.
5. **Model Inference**: 
   - PyTorch BiLSTM runs forward pass on sequence to predict AI Score & Classification.
   - Fine-tuned BERT generates parallel AI Score via huggingface transformers.
6. **Results Display**: Candidates are ranked and displayed with side-by-side BiLSTM and BERT metrics, visual indicators, and AI summaries.

## License

MIT
