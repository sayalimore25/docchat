"""
data/create_sample_pdf.py – Generates data/sample.pdf using fpdf2.

Run once:  python data/create_sample_pdf.py

The generated PDF covers retrieval-augmented generation concepts so the
evaluate.py QA pairs make semantic sense.  After running this, update the
expected_page and expected_keywords fields in evaluate.py to match what
each question should retrieve. 
"""

from pathlib import Path

try:
    from fpdf import FPDF
except ImportError:
    raise SystemExit("fpdf2 not installed. Run: pip install fpdf2")


PAGES = [
    {
        "title": "Introduction to Retrieval-Augmented Generation",
        "body": (
            "Retrieval-Augmented Generation (RAG) is an AI framework that "
            "combines a retrieval component with a generative language model. "
            "Instead of relying solely on the model's parametric knowledge, "
            "RAG fetches relevant documents from an external corpus at inference "
            "time and conditions the generator on that retrieved evidence.\n\n"
            "This approach was introduced by Lewis et al. in the 2020 paper "
            "'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks'. "
            "The key insight is that large language models encode world knowledge "
            "in their weights during pre-training, but this knowledge can become "
            "stale and may contain hallucinations. RAG addresses both problems by "
            "grounding generation in up-to-date, verifiable sources."
        ),
    },
    {
        "title": "Architecture and Components",
        "body": (
            "A RAG pipeline has three main components:\n\n"
            "1. Document Ingestion: Source documents are split into chunks, "
            "converted to dense vector embeddings, and stored in a vector "
            "database such as ChromaDB, Pinecone, or FAISS.\n\n"
            "2. Retrieval: Given a user query, the same embedding model encodes "
            "the query and performs a nearest-neighbour search in the vector "
            "store to find the most semantically similar chunks.\n\n"
            "3. Generation: The retrieved chunks are injected into the LLM prompt "
            "as context. The model is instructed to answer only from the provided "
            "context, which reduces hallucination and allows the system to cite "
            "its sources precisely."
        ),
    },
    {
        "title": "Embedding Models and Chunking Strategy",
        "body": (
            "The choice of embedding model directly affects retrieval quality. "
            "sentence-transformers/all-MiniLM-L6-v2 is a popular open-source "
            "model that produces 384-dimensional embeddings. It is small enough "
            "to run on CPU while achieving strong performance on semantic "
            "similarity benchmarks.\n\n"
            "Chunking strategy determines how documents are split before "
            "embedding. RecursiveCharacterTextSplitter is the recommended "
            "approach in LangChain. It tries to split on paragraph boundaries "
            "first (double newline), then sentence boundaries, then word "
            "boundaries, ensuring that semantic units stay together. A chunk "
            "size of 800 characters with 100-character overlap is a good "
            "default: large enough to contain meaningful context, small enough "
            "for the retriever to pinpoint the right passage."
        ),
    },
    {
        "title": "Evaluation Metrics",
        "body": (
            "Evaluating RAG systems requires measuring both the retrieval and "
            "the generation components separately.\n\n"
            "Retrieval metrics include Hit Rate (whether the gold-standard "
            "document appears in the top-k results), Mean Reciprocal Rank (MRR), "
            "and Normalised Discounted Cumulative Gain (NDCG).\n\n"
            "Generation metrics include ROUGE (n-gram overlap), BERTScore "
            "(semantic similarity via contextual embeddings), and faithfulness "
            "scores that check whether the answer is supported by the retrieved "
            "context. The RAGAS framework automates several of these metrics "
            "and is widely used in production RAG pipelines.\n\n"
            "For portfolio projects, a simple keyword-match check and manual "
            "inspection of responses against expected answers is a practical "
            "starting point."
        ),
    },
    {
        "title": "Limitations and Future Improvements",
        "body": (
            "Current RAG systems have several known limitations:\n\n"
            "1. Lost in the Middle: LLMs tend to focus on the beginning and end "
            "of a long context, missing information in the middle of the prompt.\n\n"
            "2. Chunk Boundary Issues: Relevant information sometimes spans two "
            "adjacent chunks, causing incomplete retrieval.\n\n"
            "3. Semantic Gap: The query and the relevant passage may use different "
            "vocabulary, reducing cosine similarity even when they are topically "
            "related. Hypothetical Document Embeddings (HyDE) can mitigate this.\n\n"
            "Future improvements include: hybrid search (dense + sparse BM25), "
            "re-ranking with cross-encoder models, parent-document retrieval for "
            "larger context windows, agentic RAG with tool use, and streaming "
            "multi-document synthesis."
        ),
    },
]


def create_pdf(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(20, 20, 20)

    for page in PAGES:
        pdf.add_page()

        # Title
        pdf.set_font("Helvetica", style="B", size=16)
        pdf.multi_cell(0, 10, page["title"])
        pdf.ln(4)

        # Body
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, page["body"])

    pdf.output(str(output_path))
    print(f"Created: {output_path}  ({len(PAGES)} pages)")


if __name__ == "__main__":
    out = Path(__file__).parent / "sample.pdf"
    create_pdf(out)
