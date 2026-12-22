# 📄 DocChat – AI-Powered Document Question Answering System

### Chat with your documents using Retrieval-Augmented Generation (RAG) .

🌐 Live Demo

Try DocChat here:

https://docchat-rag.streamlit.app/

<p align="center">
  <img width="1881" height="911" alt="image" src="https://github.com/user-attachments/assets/7e9abb71-784c-40df-9a1d-417018522883" />
</p>

<p align="center">
  <b>Upload Documents • Ask Questions • Get Context-Aware Answers</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google" alt="Gemini">
  <img src="https://img.shields.io/badge/Vector%20Database-ChromaDB-green" alt="ChromaDB">
  <img src="https://img.shields.io/badge/AI-RAG-purple" alt="RAG">
</p>

<p align="center">
  <a href="https://github.com/sayalimore25/docchat">GitHub Repository</a>
</p>

---

## 📌 Table of Contents

- [1. Project Overview](#-1-project-overview)
- [2. Problem Statement](#-2-problem-statement)
- [3. Project Objectives](#-3-project-objectives)
- [4. Key Features](#-4-key-features)
- [5. How DocChat Works](#-5-how-docchat-works)
- [6. System Architecture](#-6-system-architecture)
- [7. Technology Stack](#-7-technology-stack)
- [8. Project Structure](#-8-project-structure)
- [9. Installation and Setup](#-9-installation-and-setup)
- [10. Google Gemini API Configuration](#-10-google-gemini-api-configuration)
- [11. Application Usage](#-11-application-usage)
- [12. Testing and Evaluation](#-12-testing-and-evaluation)
- [13. Evaluation Metrics](#-13-evaluation-metrics)
- [14. Limitations](#-14-limitations)
- [15. Future Enhancements](#-15-future-enhancements)
- [16. Learning Outcomes](#-16-learning-outcomes)
- [17. Author](#-17-author)
- [18. Acknowledgements](#-18-acknowledgements)

---

## 🚀 1. Project Overview

**DocChat** is an AI-powered document question-answering chatbot built using **Retrieval-Augmented Generation (RAG)**.

It allows users to upload multiple PDF and TXT documents and ask questions based on their content through an interactive conversational interface.

Instead of depending entirely on the general knowledge of an AI model, DocChat retrieves relevant information from uploaded documents and uses Google's Gemini API to generate context-aware responses.

The system also provides source citations, including document names, page numbers, and relevant text excerpts, helping users understand where the answers come from.

### What makes DocChat useful?

- Users can interact with their own documents.
- Information can be retrieved using semantic similarity.
- Answers are generated using relevant document context.
- Follow-up questions can use previous conversation history.
- Source references improve answer transparency.

**The main goal is to make document searching and information retrieval faster, easier, and more interactive.**

---

## 🎯 2. Problem Statement

Reading and searching through large PDF and text documents manually can be time-consuming and inefficient.

Traditional keyword-based searching may fail to identify relevant information when users express their questions differently from the wording used in documents.

There is a need for an intelligent system that can understand user questions, retrieve relevant information from uploaded documents, and generate meaningful answers with supporting references.

**Proposed Solution:**

DocChat uses Retrieval-Augmented Generation (RAG), semantic search, vector embeddings, and Google's Gemini API to provide an interactive document question-answering experience.

---

## 🎯 3. Project Objectives

1. Develop an AI-powered document question-answering application.
2. Implement a complete Retrieval-Augmented Generation pipeline.
3. Extract and process information from PDF and TXT documents.
4. Convert text into numerical vector embeddings.
5. Store and retrieve document embeddings using ChromaDB.
6. Generate context-aware answers using Google's Gemini API.
7. Maintain conversation history for follow-up questions.
8. Display document-level and page-level source citations.
9. Evaluate the retrieval performance of the application.

---

## ✨ 4. Key Features

| No. | Feature | Description |
|---|---|---|
| 1 | Multiple Document Upload | Upload multiple PDF and TXT files. |
| 2 | Document Processing | Extract text and preserve page information. |
| 3 | Text Chunking | Divide documents into smaller overlapping chunks. |
| 4 | Semantic Search | Find relevant information using vector similarity. |
| 5 | Vector Database | Store embeddings using ChromaDB. |
| 6 | Conversational Chat | Maintain multi-turn conversation history. |
| 7 | Question Rewriting | Improve follow-up question retrieval using chat history. |
| 8 | Context-Based Answers | Generate answers using retrieved document information. |
| 9 | Source Citations | Display source files, page numbers, and text excerpts. |
| 10 | Streaming Responses | Display generated responses progressively. |
| 11 | Duplicate Detection | Avoid re-indexing identical uploaded files. |
| 12 | Retrieval Controls | Configure retrieval settings using the sidebar. |
| 13 | Chat Management | Clear conversation history and manage documents. |
| 14 | Evaluation | Measure retrieval performance and response time. |

---

## ⚙️ 5. How DocChat Works

DocChat follows a Retrieval-Augmented Generation (RAG) workflow consisting of two main processes.

### A. Document Ingestion Pipeline

**Step 1: Document Upload**

Users upload PDF or TXT files through the application interface.

**Step 2: Text Extraction**

The document loader extracts text from uploaded documents using the PDF and text processing libraries.

Page-level information is preserved for source citations.

**Step 3: Text Chunking**

The extracted text is divided into smaller overlapping chunks using Recursive Character Text Splitting.

Current configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 800 characters |
| Chunk Overlap | 100 characters |

**Step 4: Embedding Generation**

The Sentence Transformers model converts each text chunk into a numerical vector representation.

Embedding Model: `all-MiniLM-L6-v2`

**Step 5: Vector Storage**

The generated embeddings and associated metadata are stored in ChromaDB for efficient similarity-based retrieval.

### B. Question Answering Pipeline

**Step 1: User Question**

The user enters a question related to the uploaded documents.

**Step 2: Question Rewriting**

For follow-up questions, previous conversation history can be used to rewrite the query into a more retrieval-friendly question.

**Step 3: Semantic Retrieval**

The system searches ChromaDB and retrieves the most relevant document chunks using similarity search.

**Step 4: Context Preparation**

The retrieved document chunks are combined into a context for the language model.

**Step 5: Answer Generation**

The context and user question are passed to Google's Gemini API to generate an answer.

**Step 6: Response and Citations**

The application displays the generated answer along with relevant source information, such as document names, page numbers, and excerpts.

---

## 🏗️ 6. System Architecture

The following architecture illustrates the complete DocChat workflow.

```mermaid
flowchart TD
    subgraph A["Document Ingestion"]
        U["Upload PDF / TXT"]
        L["Document Loader"]
        E["Text Extraction"]
        C["Text Chunking"]
        EM["Embedding Model"]
        V[("ChromaDB Vector Store")]

        U --> L --> E --> C --> EM --> V
    end

    subgraph B["Question Answering"]
        Q["User Question"]
        R["Question Rewriting"]
        S["Semantic Search"]
        D{"Relevant Context Found?"}
        P["Build Context Prompt"]
        G["Google Gemini API"]
        AN["Generate Answer"]
        F["Fallback Response"]
        O["Display Answer and Sources"]

        Q --> R --> S --> D
        D -->|Yes| P --> G --> AN --> O
        D -->|No| F --> O
    end

    V --> S
```

### Architecture Explanation

| Component | Responsibility |
|---|---|
| Document Loader | Reads uploaded PDF and TXT files. |
| Text Chunker | Divides extracted text into smaller chunks. |
| Embedding Model | Converts text into vector representations. |
| ChromaDB | Stores and retrieves document embeddings. |
| Question Rewriter | Uses chat history to improve follow-up queries. |
| Retriever | Finds relevant document chunks. |
| Gemini API | Generates answers from retrieved context. |
| Streamlit UI | Displays the chatbot interface and responses. |

---

## 🛠️ 7. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Frontend / UI | Streamlit | Interactive chatbot interface |
| Programming Language | Python | Application development |
| RAG Framework | LangChain | RAG pipeline integration |
| Vector Database | ChromaDB | Vector storage and retrieval |
| Embedding Model | all-MiniLM-L6-v2 | Generate text embeddings |
| Large Language Model | Google Gemini API | Context-based answer generation |
| PDF Processing | pypdf | Extract PDF text |
| Text Processing | RecursiveCharacterTextSplitter | Divide text into chunks |
| Configuration | python-dotenv | Manage environment variables |
| Testing | pytest | Test application components |
| Version Control | Git and GitHub | Source code management |

---

## 📁 8. Project Structure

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

## 💻 9. Installation and Setup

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

### Step 2: Navigate to the Project Directory

```bash
cd docchat
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

The first execution may download the `all-MiniLM-L6-v2` embedding model.

### Step 5: Configure Environment Variables

Create a `.env` file using the provided template.

```bash
cp .env.example .env
```

On Windows, you can also create the `.env` file manually.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_actual_api_key
```

**Important:** Never upload your `.env` file or actual API key to GitHub.

### Step 6: Generate Sample PDF (Optional)

```bash
python data/create_sample_pdf.py
```

### Step 7: Run the Application

```bash
streamlit run app.py
```

Open your browser and navigate to:

```text
http://localhost:8501
```

### Step 8: Run Unit Tests

```bash
pytest tests/ -v
```

### Step 9: Run Evaluation

```bash
python evaluate.py --pdf data/sample.pdf --k 4
```

Evaluation results are written to `evaluation_results.md` if the evaluation script completes successfully.

---

## 🔑 10. Google Gemini API Configuration

DocChat uses Google's Gemini API for generating context-based answers.

### How to Get a Gemini API Key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in using your Google account.
3. Select **Create API key**.
4. Create or select a Google Cloud project.
5. Copy your API key.
6. Add the key to your local `.env` file.

Example:

```env
GOOGLE_API_KEY=your_actual_api_key
```

### API Key Security

- Keep your API key private.
- Never commit `.env` to GitHub.
- Add `.env` to `.gitignore`.
- Regenerate the key if it is accidentally exposed.
- Use environment variables instead of hardcoding credentials.

---

## 💬 11. Application Usage

After starting DocChat, follow these steps:

1. Open the DocChat application.
2. Navigate to the **Upload Documents** section.
3. Upload one or more PDF or TXT documents.
4. Wait until the documents are successfully indexed.
5. Enter a question related to the uploaded documents.
6. Receive an AI-generated response based on retrieved information.
7. Expand the source references to inspect the supporting document excerpts.
8. Ask follow-up questions to continue the conversation.

### Example Use Case

**Uploaded Document:** Data Structures and Algorithms PDF

**User Question:** Explain the linear search algorithm with a C program.

**Expected Application Behaviour:**

- Retrieve relevant information from the uploaded PDF.
- Identify the relevant explanation or program.
- Generate an answer using Gemini.
- Display supporting document references.

---

## 🧪 12. Testing and Evaluation

DocChat includes a testing and evaluation process to assess the reliability of its individual components and retrieval pipeline.

### Unit Testing

Run the test suite using:

```bash
pytest tests/ -v
```

The test modules cover:

| Test File | Testing Area |
|---|---|
| test_chunker.py | Text chunking functionality |
| test_loader.py | PDF and TXT document loading |
| test_vectorstore.py | Vector database operations |

### RAG Evaluation

Run the evaluation script:

```bash
python evaluate.py --pdf data/sample.pdf --k 4
```

The evaluation script can be used to assess retrieval performance and response-related measurements according to its implemented evaluation logic.

---

## 📊 13. Evaluation Metrics

The following metrics are intended to measure the performance of the DocChat system.

| Metric | Purpose | Result |
|---|---|---|
| Retrieval Hit Rate | Measures whether relevant information is retrieved. | To be measured |
| Keyword Match Accuracy | Measures keyword overlap with expected answers. | To be measured |
| Average Response Time | Measures the time required to generate responses. | To be measured |

**Note:** Replace the placeholders with actual results generated by the evaluation script. Do not report unmeasured values.

---

## ⚠️ 14. Limitations

1. **Scanned PDFs:** The pypdf library cannot directly extract text from image-only PDFs. OCR processing is required.
2. **Local Storage:** ChromaDB data is stored on the local filesystem, and persistence depends on the execution environment.
3. **API Rate Limits:** Gemini API requests are subject to the quotas and rate limits of the selected API plan.
4. **Language Support:** The `all-MiniLM-L6-v2` embedding model is primarily optimized for English.
5. **Tables and Figures:** Complex tables, diagrams, and images may not be extracted accurately using basic PDF text extraction.
6. **Internet Dependency:** Gemini API calls require an active internet connection.
7. **Retrieval Accuracy:** The quality of answers depends on document quality, chunking, retrieval relevance, and the language model.

---

## 🔮 15. Future Enhancements

The following improvements can make DocChat more powerful and scalable.

- [ ] **Hybrid Search:** Combine dense vector search with BM25 keyword search.
- [ ] **Cross-Encoder Reranking:** Improve retrieval accuracy by reranking relevant chunks.
- [ ] **Parent Document Retrieval:** Retrieve broader context for better answers.
- [ ] **Persistent Vector Database:** Integrate a hosted vector database such as Pinecone or Qdrant.
- [ ] **OCR Integration:** Support scanned PDF documents.
- [ ] **Advanced Document Processing:** Improve table, image, and diagram extraction.
- [ ] **RAGAS Integration:** Evaluate faithfulness, answer relevance, and context precision.
- [ ] **Docker Support:** Simplify application setup and environment management.
- [ ] **Multilingual Support:** Support documents and questions in multiple languages.
- [ ] **User Authentication:** Add secure user accounts and document management.

---

## 📚 16. Learning Outcomes

Through this project, the following technical concepts and practical skills are demonstrated:

- Understanding of Retrieval-Augmented Generation (RAG).
- Practical implementation of Large Language Model integration.
- Working with Google Gemini API.
- Understanding vector embeddings and semantic search.
- Implementing document processing and text chunking.
- Working with ChromaDB vector storage.
- Developing interactive applications using Streamlit.
- Managing Python dependencies and environment variables.
- Writing unit tests using pytest.
- Using Git and GitHub for version control.

---

## 👩‍💻 17. Author

**Sayali Sadanand More**

Engineering Student | AI & Machine Learning Enthusiast

Interested in Artificial Intelligence, Machine Learning, Python Development, and building practical software applications.

**GitHub:** [@sayalimore25](https://github.com/sayalimore25)

**Project Repository:** [DocChat – RAG Chatbot](https://github.com/sayalimore25/docchat)

---

## 🙏 18. Acknowledgements

Special thanks to the developers and communities behind the technologies used in this project.

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [LangChain](https://www.langchain.com/)
- [Google AI Studio](https://aistudio.google.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Hugging Face](https://huggingface.co/)
- [Pytest](https://docs.pytest.org/)

---

<p align="center">
  <b>⭐ If you find this project interesting, consider giving the repository a star!</b>
</p>

<p align="center">
  Built with Python, RAG, and Google Gemini.
</p>
