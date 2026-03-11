# LocalVault: Learn Retrieval-Augmented Generation (RAG)

Welcome to the LocalVault repository! This project is a simple, educational implementation of a Retrieval-Augmented Generation (RAG) pipeline built using Python. RAG fundamentally consists of two steps:
1. Turning your documents into vectors (Embedding using nomic-embed-text-v2-moe and Indexing using Faiss).
2. Querying those vectors to answer questions (Retrieving and Generating).

This process is split into two straightforward scripts: `pdf2vectorDB.py` and `query2vectorDB.py`.

---

## 1. Building the Database: `pdf2vectorDB.py`
This script acts as the foundational layer. It processes a PDF document, turns text into numerical vectors using Embeddings model: [nomic-embed-text-v2-moe](https://ollama.com/library/nomic-embed-text-v2-moe), and saves these so we don't have to process the document every time we ask a question.

### The Pipeline Process:
* **Reading PDF (`P1`)**: We use `PyPDF2` to extract pure text from the PDF.
  * **Variables:** `full_text` stores the combined text, `tot_pages` holds the total page count, and `avg_char_per_page` gives us a baseline for estimating which page text comes from.
* **Chunking (`P2`)**: Feeding a whole document into an LLM at once isn't efficient. We break `full_text` into manageable pieces using basic Python string slicing.
  * **Variables:** `chunks` stores the text segments (400 chars each with a 100 char overlap to maintain context). `chunks_metadata` estimates the page number for each chunk so the AI can cite its sources.
* **Embeddings (`P3`)**: We use `ollama.embeddings` with the `nomic-embed-text-v2-moe` model to translate each text chunk into a 768-dimensional vector (an array of numbers capturing the meaning behind the text).
* **Indexing (`P4`)**: We use `faiss` library to index these text vectors. Think of this as creating an incredibly fast search engine specifically for our embeddings.
  * **Output:** Saves the Faiss index locally as `str2vector.index`.
* **Saving Metadata (`P5`)**: Using the `pickle` library, we serialize and save our core variables (`chunks`, `metadata`, and `tot_pages`) locally as `chunks.pkl` to reuse in `query2vectorDB.py`.

---

## 2. Querying the Database: `query2vectorDB.py`
This script handles the interactive part. It loads the database we built and lets users chat directly with the context of the document.

### The Pipeline Process:
* **Loading Prerequisite Data (`P1`)**: Uses `faiss.read_index()` to unpack `str2vector.index` and opens `chunks.pkl` to restore our context chunks and metadata.
* **Persona Configuration**: We take a dynamic input `ai_role` allowing the chatbot to adopt a specific personality (like Lawyer, Engineer or General) based on the context.
* **Query Embedding (`P2`)**: Similar to the first script, when a user asks a question (`user_query`), we pass it through the exact same `nomic-embed-text-v2-moe` model to get a `query_vector`.
* **Vector Search**: The magic happens with `index.search()`. We compare our `query_vector` directly against the vectors mapped in our Faiss index. It returns the 3 most relevant matches.
* **Context Assembly**: We retrieve the corresponding text (`chunk_text`) and page numbers (`page_num`) from our loaded `pickle_data` using the indices returned from the search.
* **LLM Generation**: We format the context into a prompt and feed it to `llama3.2` via `ollama.chat`. The powerful LLaMA model processes both our extracted text constraints and the user query to give an accurate, context-aware answer!

---

## Prerequisites and Running
- Install the required packages via standard python tooling: `PyPDF2`, `faiss-cpu`, `numpy` and the `ollama` python bindings using `pip install -r requirements.txt` and to install LLM models: **Embedding Model**: `ollama pull nomic-embed-text-v2-moe` & **Transformer Model**: `ollama pull llama3.2`
- Ensure `ollama` is installed with `llama3.2` and `nomic-embed-text-v2-moe` models downloaded locally. Embedding Model:  `ollama pull nomic-embed-text-v2-moe` & Transformer Model: `ollama pull llama3.2`

**Execution Order:**
1. Run `python pdf2vectorDB.py` first to generate your vector indices and pickles.
2. Run `python query2vectorDB.py` to launch your interactive chat!
