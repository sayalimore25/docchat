# DocChat – Evaluation Results

**PDF tested:** `sample.pdf`  
**k (chunks retrieved):** 4  
**Total questions:** 12

## Summary Metrics

| Metric | Value |
|--------|-------|
| Retrieval hit rate | 75% |
| Keyword match accuracy | 67% |
| Avg response time | 4.41s |

> **Retrieval hit rate** measures whether the expected source page appeared
> in the top-k retrieved chunks. Set `expected_page` in the QA_PAIRS list to enable it.

> **Keyword match accuracy** checks whether all `expected_keywords` appear in the answer.
> Set `expected_keywords` in QA_PAIRS to enable it.

## Per-Question Results

### Q01 ✅
**Question:** What is Retrieval-Augmented Generation?  
**Retrieved pages:** [1, 2, 4, 5]  
**Response time:** 9.36s  
**Hit (page 1 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> Retrieval-Augmented Generation (RAG) is an AI framework that combines a retrieval component with a generative language model. It fetches relevant documents from an external corpus at inference time and conditions the generator on that retrieved evidence, rather than relying solely on the model's parametric knowledge (Page 1).

### Q02 ✅
**Question:** Who introduced the RAG framework and when?  
**Retrieved pages:** [2, 4, 5]  
**Response time:** 6.87s  
**Hit (page 1 retrieved):** No  
**Keyword match:** No  

**Answer:**
> I couldn't find this in the uploaded documents.

### Q03 ✅
**Question:** What are the three main components of a RAG pipeline?  
**Retrieved pages:** [2, 4, 5]  
**Response time:** 2.56s  
**Hit (page 2 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> The three main components of a RAG pipeline are:
1. Document Ingestion
2. Retrieval
3. Generation

(Page 2)

### Q04 ✅
**Question:** What vector databases are mentioned in the document?  
**Retrieved pages:** [2]  
**Response time:** 3.96s  
**Hit (page 2 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> The vector databases mentioned in the document are ChromaDB, Pinecone, and FAISS (Page 2).

### Q05 ✅
**Question:** What embedding model is recommended and what are its dimensions?  
**Retrieved pages:** [3, 2]  
**Response time:** 6.30s  
**Hit (page 3 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> The recommended open-source embedding model is `sentence-transformers/all-MiniLM-L6-v2`, and it produces 384-dimensional embeddings (Page 3).

### Q06 ✅
**Question:** What is RecursiveCharacterTextSplitter?  
**Retrieved pages:** [3]  
**Response time:** 2.49s  
**Hit (page 3 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> RecursiveCharacterTextSplitter is the recommended chunking approach in LangChain that determines how documents are split before embedding. It tries to split on paragraph boundaries first (double newline), then sentence boundaries, and then word boundaries to ensure semantic units stay together (Page 3).

### Q07 ✅
**Question:** What chunk size and overlap are recommended?  
**Retrieved pages:** [3, 3]  
**Response time:** 6.78s  
**Hit (page 3 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> A chunk size of 800 characters with 100-character overlap is recommended (Page 3).

### Q08 ✅
**Question:** What retrieval metrics are mentioned for evaluating RAG systems?  
**Retrieved pages:** [4, 2, 5, 1]  
**Response time:** 6.72s  
**Hit (page 4 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> Based on the provided documents, the retrieval metrics mentioned for evaluating RAG systems are:
- Hit Rate
- Mean Reciprocal Rank (MRR)
- Normalised Discounted Cumulative Gain (NDCG)

(Page 4)

### Q09 ✅
**Question:** What is the RAGAS framework?  
**Retrieved pages:** [2, 4, 5]  
**Response time:** 3.07s  
**Hit (page 4 retrieved):** Yes  
**Keyword match:** No  

**Answer:**
> The RAGAS framework automates several evaluation metrics and is widely used in production RAG pipelines (Page 4).

### Q10 ✅
**Question:** What is the lost in the middle problem?  
**Retrieved pages:** []  
**Response time:** 0.05s  
**Hit (page 5 retrieved):** No  
**Keyword match:** No  

**Answer:**
> I couldn't find this in the uploaded documents.

### Q11 ✅
**Question:** What future improvements are suggested for RAG systems?  
**Retrieved pages:** [5, 4, 2]  
**Response time:** 4.70s  
**Hit (page 5 retrieved):** Yes  
**Keyword match:** Yes  

**Answer:**
> Future improvements suggested for RAG systems include:
* Hybrid search (dense + sparse BM25)
* Re-ranking with cross-encoder models
* Parent-document retrieval for larger context windows
* Agentic RAG with tool use
* Streaming multi-document synthesis

(Page 5)

### Q12 ✅
**Question:** What is HyDE and what problem does it solve?  
**Retrieved pages:** []  
**Response time:** 0.04s  
**Hit (page 5 retrieved):** No  
**Keyword match:** No  

**Answer:**
> I couldn't find this in the uploaded documents.
