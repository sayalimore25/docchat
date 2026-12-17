# 📄 DocChat – RAG-Based Document Question Answering Chatbot



## 📸 Application Preview

<img width="1881" height="911" alt="image" src="https://github.com/user-attachments/assets/e6def695-c06d-4e8b-bad1-4040d6f9c822" />


**GitHub Repository:** https://github.com/sayalimore25/docchat

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [How It Works](#-how-it-works)
4. [System Architecture](#-system-architecture)
5. [Technology Stack](#-technology-stack)
6. [Project Structure](#-project-structure)
7. [Installation and Setup](#-installation-and-setup)
8. [Google Gemini API Configuration](#-google-gemini-api-configuration)
9. [Evaluation Results](#-evaluation-results)
10. [Limitations](#-limitations)
11. [Future Enhancements](#-future-enhancements)
12. [Author](#-author)

---

## 🚀 Overview

**DocChat** is an intelligent Retrieval-Augmented Generation (RAG) chatbot that allows users to upload multiple PDF and TXT documents and ask questions based on their content.

Instead of generating answers from general knowledge, DocChat retrieves relevant information from uploaded documents and uses Google's Gemini API to generate context-based responses.

It also provides source citations, including document names, page numbers, and relevant text excerpts.

The project demonstrates the practical implementation of document processing, semantic search, vector databases, Large Language Models (LLMs), and conversational AI.

### 🎯 Project Objectives

- Build an intelligent document question-answering system.
- Implement a complete Retrieval-Augmented Generation pipeline.
- Retrieve relevant information using vector embeddings.
- Generate context-aware answers using Gemini.
- Provide source references for better transparency.
- Develop a practical AI-based application.

---

## ✨ Key Features

| No. | Feature | Description |
|---|---|---|
| 1 | Multiple Document Upload | Upload multiple PDF and TXT files. |
| 2 | Document Processing | Extract text and divide it into smaller chunks. |
| 3 | Semantic Search | Retrieve relevant document chunks using embeddings. |
| 4 | Vector Database | Store document embeddings using ChromaDB. |
| 5 | Conversational Chat | Maintain multi-turn conversation history. |
| 6 | Question Rewriting | Improve follow-up question retrieval using chat history. |
| 7 | Context-Based Answers | Generate answers using retrieved document information. |
| 8 | Source Citations | Display source files, page numbers, and text excerpts. |
| 9 | Streaming Responses | Display generated responses progressively. |
| 10 | Chat Controls | Clear chat, manage documents, and adjust retrieval settings. |
| 11 | Duplicate Detection | Avoid re-indexing identical uploaded files. |
| 12 | Evaluation | Measure retrieval performance and response time. |

---

## ⚙️ How It Works

DocChat follows a Retrieval-Augmented Generation (RAG) workflow.

### Step 1: Document Upload
Users upload PDF or TXT documents through the application interface.

### Step 2: Text Extraction
The document loader extracts text and preserves page-level information.

### Step 3: Text Chunking
The extracted text is divided into smaller overlapping chunks.

**Chunking Configuration:**
- Chunk size: 800 characters
- Chunk overlap: 100 characters

### Step 4: Embedding Generation
The Sentence Transformers model converts text chunks into numerical vector representations.

**Embedding Model:** `all-MiniLM-L6-v2`

### Step 5: Vector Storage
The generated embeddings and associated document metadata are stored in ChromaDB.

### Step 6: Question Processing
The user enters a question. Follow-up questions can be rewritten using previous conversation history.

### Step 7: Similarity Search
The system searches ChromaDB and retrieves the most relevant document chunks.

### Step 8: Answer Generation
The retrieved context is passed to the Gemini model to generate a response.

### Step 9: Source Display
The final answer is displayed with relevant document names, page numbers, and source excerpts.

---

## 🏗️ System Architecture

The following diagram illustrates the document ingestion and question-answering pipelines.

```mermaid
flowchart TD
    A[User Uploads PDF or TXT] --> B[Document Loader]
    B --> C[Text Extraction]
    C --> D[Text Chunking]
    D --> E[Embedding Model]
    E --> F[(ChromaDB Vector Store)]

    G[User Question] --> H[Question Rewriting]
    H --> I[Semantic Search]
    F --> I

    I --> J{Relevant Context Found?}
    J -->|Yes| K[Build Context Prompt]
    J -->|No| L[Fallback Response]

    K --> M[Google Gemini API]
    M --> N[Generate Answer]
    N --> O[Display Answer and Sources]
    L --> O
```

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend / UI | Streamlit | Interactive chatbot interface |
| Programming Language | Python | Application development |
| RAG Framework | LangChain | Document retrieval and LLM integration |
| Vector Database | ChromaDB | Store and retrieve embeddings |
| Embedding Model | all-MiniLM-L6-v2 | Convert text into vectors |
| Large Language Model | Google Gemini API | Generate context-based answers |
| PDF Processing | pypdf | Extract PDF text |
| Configuration | python-dotenv | Manage environment variables |
| Testing | pytest | Test application components |
| Version Control | Git and GitHub | Source code management |

---

## 📁 Project Structure

```text
docchat/
│
├── app.py                    # Main application interface
├── config.py                 # Application configuration
├── evaluate.py               # RAG evaluation script
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .gitignore                # Git ignored files
│
├── assets/
│   └── docchat-demo.png      # Application screenshot
│
├── rag/
│   ├── __init__.py
│   ├── loader.py             # PDF and TXT document loading
│   ├── chunker.py            # Text chunking
│   ├── vectorstore.py        # ChromaDB operations
│   └── chain.py              # RAG chain and Gemini integration
│
├── data/
│   └── create_sample_pdf.py  # Generate sample PDF
│
├── tests/
│   ├── __init__.py
│   ├── test_chunker.py       # Chunking tests
│   ├── test_loader.py        # Document loading tests
│   └── test_vectorstore.py   # Vector store tests
│
├── README.md
└── evaluation_results.md     # Evaluation report (if generated)
```

---

## 💻 Installation and Setup

Follow these instructions to run DocChat on your local machine.

### Prerequisites

Make sure you have:

- Python 3.10 or later
- Git installed
- A Google Gemini API key
- Internet connection for downloading dependencies and the embedding model

### Step 1: Clone the Repository

```bash
git clone https://github.com/sayalimore25/docchat.git
```

Navigate to the project directory:

```bash
cd docchat
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

The first execution may download the `all-MiniLM-L6-v2` embedding model.

### Step 4: Configure Environment Variables

Create a `.env` file using the provided template:

```bash
cp .env.example .env
```

On Windows, you can also create `.env` manually.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_actual_api_key
```

**Important:** Never upload your `.env` file or actual API key to GitHub.

### Step 5: Generate Sample PDF (Optional)

```bash
python data/create_sample_pdf.py
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open your browser at:

```text
http://localhost:8501
```

### Step 7: Run Unit Tests

```bash
pytest tests/ -v
```

### Step 8: Run Evaluation

```bash
python evaluate.py --pdf data/sample.pdf --k 4
```

Evaluation results are written to `evaluation_results.md` if the evaluation script completes successfully.

---

## 🔑 Google Gemini API Configuration

DocChat uses Google's Gemini API for generating responses.

### How to Get an API Key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in using your Google account.
3. Select **Create API key**.
4. Create or select a Google Cloud project.
5. Copy your API key.
6. Add it to your local `.env` file.

Example:

```env
GOOGLE_API_KEY=your_actual_api_key
```

**Security Note:** Keep your API key private. Never commit API keys to GitHub or share them publicly.

---

## 📊 Evaluation Results

DocChat includes an evaluation script to measure the performance of its RAG pipeline.

Run:

```bash
python evaluate.py --pdf data/sample.pdf --k 4
```

The following metrics can be reported after running the evaluation.

| Evaluation Metric | Result |
|---|---|
| Retrieval Hit Rate | To be measured |
| Keyword Match Accuracy | To be measured |
| Average Response Time | To be measured |

**Note:** Update this table using actual results generated by your evaluation script. Do not report estimated values as measured results.

---

## ⚠️ Limitations

1. **Scanned PDFs:** The pypdf library cannot directly extract text from image-only PDFs. OCR processing is required.
2. **Storage:** Local ChromaDB data is stored on the local filesystem. Its persistence depends on the storage environment.
3. **API Rate Limits:** Gemini API requests are subject to the quotas and rate limits of the selected API plan.
4. **Language Support:** The `all-MiniLM-L6-v2` embedding model is primarily optimized for English.
5. **Tables and Figures:** Complex tables, diagrams, and images may not be extracted accurately using basic PDF text extraction.
6. **Internet Dependency:** Gemini API calls require an active internet connection.

---

## 🔮 Future Enhancements

The following improvements can make DocChat more powerful:

- [ ] Hybrid Search using dense embeddings and BM25.
- [ ] Cross-Encoder Reranking for better retrieval accuracy.
- [ ] Parent Document Retrieval for improved context.
- [ ] Persistent Vector Database using Pinecone or Qdrant.
- [ ] OCR support for scanned PDF documents.
- [ ] Improved table and image extraction.
- [ ] RAGAS integration for advanced RAG evaluation.
- [ ] Docker-based deployment.
- [ ] Multilingual document retrieval.
- [ ] User authentication and document management.

---

## 👩‍💻 Author

**Sayali Sadanand More**

Engineering Student | AI & Machine Learning Enthusiast

**GitHub:** https://github.com/sayalimore25

---

## ⭐ Acknowledgements

- [LangChain](https://www.langchain.com/)
- [Google AI Studio](https://aistudio.google.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Hugging Face](https://huggingface.co/)
- [Streamlit](https://streamlit.io/)

---

**If you find this project interesting, consider giving the repository a ⭐ on GitHub!**
