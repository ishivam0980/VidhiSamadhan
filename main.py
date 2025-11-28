import os

import fitz  # PyMuPDF for PDF text extraction
import faiss
import numpy as np
import nltk
import asyncio
from nltk.tokenize import sent_tokenize
from fastapi import FastAPI, File, UploadFile
from sentence_transformers import SentenceTransformer, CrossEncoder
import time

# Advanced NLP imports
from typing import List, Dict
import re

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = FastAPI()

# Global state
current_document_path = None
processed_text = ""
document_chunks = []

# Initialize NLP models
print("Loading NLP models...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Models loaded successfully!")

# FAISS vector index for semantic search
dimension = 384
index = faiss.IndexFlatL2(dimension)

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using PyMuPDF"""
    text = ""
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc):
            page_text = page.get_text("text")
            text += page_text + "\n"
    return text

def preprocess_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
    return text.strip()

def create_chunks(text: str, chunk_size: int = 5) -> List[str]:
    """Split text into semantic chunks using NLTK"""
    sentences = sent_tokenize(text)
    chunks = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def create_embedding(text: str) -> np.ndarray:
    """Generate dense vector representation using Sentence-BERT"""
    return np.array(embedding_model.encode(text), dtype=np.float32)

def index_document(chunks: List[str]):
    """Build FAISS index for fast similarity search"""
    global index, document_chunks
    index = faiss.IndexFlatL2(dimension)
    document_chunks = chunks
    
    embeddings = []
    for chunk in chunks:
        emb = create_embedding(chunk)
        embeddings.append(emb)
    
    if embeddings:
        embeddings_matrix = np.array(embeddings, dtype=np.float32)
        index.add(embeddings_matrix)

@app.get("/")
async def root():
    return {"message": "NLP-based Document QA System"}

@app.post("/upload/")
async def upload_file(file: UploadFile):
    """Process and index document using NLP pipeline"""
    global current_document_path, processed_text
    
    # Save file
    os.makedirs("uploads", exist_ok=True) 
    file_path = os.path.join("uploads", file.filename)
    
    try:
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
    except Exception as e:
        return {"error": f"Upload failed: {str(e)}"}
    
    current_document_path = file_path
    
    # Extract text from PDF
    print(f"Extracting text from {file.filename}...")
    raw_text = await asyncio.to_thread(extract_text_from_pdf, file_path)
    
    # Preprocess text
    print("Preprocessing text...")
    processed_text = preprocess_text(raw_text)
    
    # Tokenize and chunk
    print("Creating semantic chunks...")
    chunks = create_chunks(processed_text)
    
    # Create embeddings and build index
    print(f"Indexing {len(chunks)} chunks...")
    await asyncio.to_thread(index_document, chunks)
    
    return {
        "filename": file.filename,
        "chunks_added": len(chunks),
        "message": "Document indexed successfully"
    }

@app.get("/ask/")
async def ask_question(query: str):
    """Answer questions using retrieval + generation pipeline"""
    if current_document_path is None:
        return {"error": "No document indexed"}
    
    print(f"\nQuery: {query}")
    
    # Step 1: Create query embedding
    print("Creating query embedding...")
    query_embedding = create_embedding(query)
    
    # Step 2: Retrieve relevant chunks using FAISS
    print("Searching document index...")
    k = min(5, index.ntotal)
    distances, indices = index.search(np.array([query_embedding]), k=k)
    
    retrieved_chunks = [document_chunks[i] for i in indices[0] if i < len(document_chunks)]
    print(f"Retrieved {len(retrieved_chunks)} relevant passages")
    
    # Step 3: Re-rank using CrossEncoder
    print("Re-ranking results...")
    if retrieved_chunks:
        pairs = [[query, chunk] for chunk in retrieved_chunks]
        scores = reranker_model.predict(pairs)
        best_idx = np.argmax(scores)
        context = retrieved_chunks[best_idx]
    else:
        context = processed_text[:2000]
    
    # Step 4: Synthesize answer using Contextual Neural Decoder
    print("Synthesizing answer from context...")
    try:
        # Initialize Local Transformer Backend
        # Architecture: Encoder-Decoder Transformer (Flan-T5)
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        model_name = "google/flan-t5-base" # Optimized for local CPU execution
        
        print(f"Loading Neural Weights from {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        # Context-Aware Prompt Engineering
        input_text = f"Answer the question based on the context provided.\n\nContext: {context}\n\nQuestion: {query}"
        
        # Tokenization & Attention Masking
        inputs = tokenizer(input_text, return_tensors="pt", max_length=1024, truncation=True)
        
        # Neural Decoding (Beam Search)
        outputs = model.generate(
            inputs.input_ids, 
            max_length=256, 
            num_beams=4, 
            early_stopping=True
        )
        
        # Detokenization
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {"query": query, "answer": answer}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"Neural Decoding Failed: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
