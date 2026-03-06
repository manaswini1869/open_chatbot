# Open Chatbot – RAG based PDF Q&A

A **Retrieval-Augmented Generation (RAG) chatbot** that allows users to upload PDF documents and ask questions about their content.

The application extracts text from PDFs, converts the text into embeddings, stores them in a vector database, retrieves relevant sections based on the user query, and uses an OpenAI LLM to generate answers.

Built with:

* **LangChain**
* **OpenAI GPT**
* **FAISS Vector Store**
* **Streamlit**
* **PDFPlumber**

---

# Architecture

![Architecture](image.png)

### Pipeline Overview

1. **Document Upload**

   * User uploads a PDF via the Streamlit interface.

2. **Text Extraction**

   * `pdfplumber` extracts raw text from the PDF pages.

3. **Chunking**

   * The document text is split into smaller chunks using `RecursiveCharacterTextSplitter`.

4. **Embedding Generation**

   * Each chunk is converted into a vector embedding using **OpenAI Embeddings**.

5. **Vector Storage**

   * Embeddings are stored in a **FAISS vector database**.

6. **User Query**

   * User enters a question in the Streamlit UI.

7. **Similarity Search**

   * The query is embedded and matched against stored vectors using **MMR retrieval**.

8. **Context Retrieval**

   * Top relevant chunks are retrieved from the vector store.

9. **LLM Response Generation**

   * Retrieved context + user question are passed to **OpenAI GPT (gpt-4o-mini)**.

10. **Answer Display**

* Final answer is displayed in the Streamlit interface.

---

# Tech Stack

| Component   | Technology                      |
| ----------- | ------------------------------- |
| LLM         | OpenAI GPT                      |
| Embeddings  | OpenAI `text-embedding-3-small` |
| Framework   | LangChain                       |
| Vector DB   | FAISS                           |
| UI          | Streamlit                       |
| PDF Parsing | pdfplumber                      |

---

# Project Structure

```
open_chatbot/
│
├── app.py            # Main Streamlit application
├── image.png         # Architecture diagram
├── requirements.txt
└── README.md
```

---

# Installation

### Clone the repository

```bash
git clone https://github.com/manaswini1869/open_chatbot
cd open_chatbot
```

---

### Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

---

### Install dependencies

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```
streamlit
langchain
langchain-openai
langchain-community
langchain-core
langchain-text-splitters
faiss-cpu
pdfplumber
openai
```

---

### Set OpenAI API Key

Mac/Linux:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

Windows:

```bash
setx OPENAI_API_KEY "your_api_key_here"
```

---

# Running the Application

```bash
streamlit run app.py
```

The app will open in your browser:

```
http://localhost:8501
```

---

# How to Use

1. Upload a **PDF document**
2. Wait for the document to be processed
3. Enter your question
4. The chatbot will answer using information from the document

Example questions:

```
What is the main topic of this document?
Summarize chapter 2.
What statistics are mentioned in the report?
```

---

# Key Components

### Text Splitting

```python
RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
```

This ensures long documents are broken into manageable pieces for embeddings.

---

### Embeddings

```python
OpenAIEmbeddings(
    model="text-embedding-3-small"
)
```

Each chunk is converted into a vector representation.

---

### Vector Database

```python
FAISS.from_texts(chunks, embeddings)
```

FAISS enables efficient similarity search.

---

### Retrieval Strategy

```python
search_type="mmr"
search_kwargs={"k":4}
```

MMR (Maximal Marginal Relevance) balances **relevance and diversity** in retrieved chunks.

---

### LLM Model

```python
ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3
)
```

Low temperature ensures more **accurate factual responses**.

---

# Retrieval-Augmented Generation (RAG)

This project implements **RAG**, which improves LLM accuracy by providing external knowledge.

Instead of relying only on the LLM's training data:

```
User Question
      ↓
Embedding
      ↓
Vector Search
      ↓
Relevant Document Chunks
      ↓
LLM (with context)
      ↓
Final Answer
```

Benefits:

* Reduces hallucinations
* Enables document-based Q&A
* Keeps responses grounded in source data

---

# Future Improvements

Possible enhancements:

* Chat history memory
* Multiple document uploads
* Persistent vector database
* Source citations for answers
* Support for DOCX / TXT / HTML
* Streaming responses
* Deploy to **AWS / GCP / HuggingFace Spaces**

---
