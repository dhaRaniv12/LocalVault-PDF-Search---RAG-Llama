# Offline PDF Q&A: 100% Private Document Chat

A completely private tool to ask questions about your PDF files and find precise answers fast. **Everything runs locally on your PC—no data is ever sent to the internet.** 

Built with **Python**, **PyPDF2**, **Faiss**, and **Ollama** (Nomic embeddings & LLaMA 3.2).

## How it works
1. **`pdf2vectorDB.py`**: Extracts text from your PDF, converts it to searchable numbers (vectors), and saves them locally for fast lookup.
2. **`query2vectorDB.py`**: Searches those saved vectors to find relevant text from your document, and uses an AI model to answer your questions accurately (with page numbers!).

---

## Setup & Run

### Prerequisites
1. Install [Ollama](https://ollama.com/download).
2. Download the offline AI models: 
   ```bash
   ollama pull nomic-embed-text-v2-moe
   ollama pull llama3.2
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Execution
1. **Process your document**: `python pdf2vectorDB.py`
2. **Start chatting**: `python query2vectorDB.py`
