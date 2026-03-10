# 🏥 Medical Document Q&A Assistant (RAG)

A local AI-powered chatbot that reads medical PDFs and answers questions about them — with **no API key required**. Runs 100% on your machine using Ollama + Mistral.

## 🎯 Use Cases
- Query clinical guidelines instantly
- Extract key information from research papers
- Summarize patient reports or medical records
- Navigate lengthy WHO / FDA / hospital documents

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM | Mistral (via Ollama — local & free) |
| RAG Framework | LangChain |
| Embeddings | sentence-transformers (HuggingFace) |
| Vector Store | FAISS |
| UI | Streamlit |
| PDF Loader | PyPDF |

## 🚀 Quick Start

### 1. Install Ollama
Download from https://ollama.com/download and run:
```bash
ollama pull mistral
```

### 2. Clone and install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/medical-rag-assistant.git
cd medical-rag-assistant
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## 📸 How It Works

```
PDF Document
     │
     ▼
[PyPDF Loader] → Split into chunks → [FAISS Vector Store]
                                              │
User Question ──────────────────────► [Retriever] → Top 4 relevant chunks
                                              │
                                     [Mistral LLM]
                                              │
                                         Answer ✅
```

## 📁 Project Structure
```
medical-rag-assistant/
├── app.py              # Streamlit UI and chat logic
├── rag_pipeline.py     # PDF loading, embeddings, RAG chain
├── requirements.txt    # Python dependencies
└── README.md
```

## 💡 Why This Project?
Built as a demonstration of Retrieval-Augmented Generation (RAG) applied to the healthcare domain. Combines deep domain knowledge with modern LLM techniques — running entirely locally for privacy-sensitive medical data.

## 🔒 Privacy First
All processing is **local**. No data is sent to any external server. Ideal for sensitive medical documents.

## 📬 Contact
Feel free to open an issue or reach out on LinkedIn.
