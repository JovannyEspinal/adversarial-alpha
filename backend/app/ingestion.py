import json
import os
import httpx
import chromadb
from app.config import config, edgar_config, edgar_user_agent_headers
from app.models import Filing, FilingIndexes, parse_filings
from llama_index.core import Document, VectorStoreIndex, SimpleKeywordTableIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from bs4 import BeautifulSoup

cik_mapping_file_path = config["paths"]["cik_mapping"]
chroma_client = chromadb.PersistentClient(path=config["paths"]["chroma_db"])

with open(cik_mapping_file_path) as f:
    cik_map = json.load(f)

def cik_number(ticker: str) -> str:
    return cik_map[ticker]

def fetch_filing_list(cik: str) -> list[Filing]:
    padded_cik = cik.zfill(10)
    url = edgar_config["submissions_url"].format(cik=padded_cik)

    response = httpx.get(url, headers=edgar_user_agent_headers)

    filings_json = response.json()

    recent_filings = filings_json["filings"]["recent"]

    return parse_filings(cik, recent_filings, config["indexing"]["max_years"])

def fetch_filing_html(filing: Filing) -> str:
    cleaned_accession_number = filing.accession_number.replace("-", "")

    url = edgar_config["filings_url"].format(
        cik=filing.cik,
        accession=cleaned_accession_number,
        document=filing.primary_document
    )

    response = httpx.get(url, headers=edgar_user_agent_headers)

    filings_html = response.text

    return filings_html

def parse_filing_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    for tag in soup.find_all("div", style=lambda s: s and "display:none" in s):
        tag.decompose()

    for tag in soup.find_all("ix:header"):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = text.splitlines()
    cleaned_lines = [line.strip() for line in lines if line.strip()]

    return "\n".join(cleaned_lines)

def document_from_filing(filing: Filing, parsed_text: str) -> Document:
    doc = Document(
        text=parsed_text,
        metadata={
            "document": filing.primary_document,
            "document_description": filing.primary_doc_description,
            "form": filing.form,
            "filing_date": filing.filing_date
        }
    )

    return doc


def _get_chroma_collection(ticker: str):
    return chroma_client.get_or_create_collection(f"{ticker}_vector")

def _get_chroma_vector_store(ticker: str):
    collection = _get_chroma_collection(ticker)
    return ChromaVectorStore(chroma_collection=collection)

def vector_store_index(documents: list[Document], ticker: str) -> VectorStoreIndex:
    vector_store = _get_chroma_vector_store(ticker)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(documents, storage_context=storage_context)

def load_vector_index(ticker: str) -> VectorStoreIndex:
    vector_store = _get_chroma_vector_store(ticker)
    return VectorStoreIndex.from_vector_store(vector_store)

def keyword_table_store_index(documents: list[Document]) -> SimpleKeywordTableIndex:
    index = SimpleKeywordTableIndex.from_documents(documents)
    return index

def _sse(agent: str, message: str, type: str = "info") -> dict:
    return {
        "event": "log",
        "data": json.dumps({"agent": agent, "message": message, "type": type})
    }

def _progress(percent: int, status_text: str = "") -> dict:
    return {
        "event": "progress",
        "data": json.dumps({"percent": percent, "status_text": status_text})
    }

def _docs_cache_path(ticker: str) -> str:
    return os.path.join(config["paths"]["chroma_db"], f"{ticker}_docs.json")


def _save_documents(ticker: str, documents: list[Document]):
    docs_data = []
    for doc in documents:
        docs_data.append({
            "text": doc.text,
            "metadata": doc.metadata
        })
    with open(_docs_cache_path(ticker), "w") as f:
        json.dump(docs_data, f)


def _load_documents(ticker: str) -> list[Document]:
    with open(_docs_cache_path(ticker)) as f:
        docs_data = json.load(f)
    return [Document(text=d["text"], metadata=d["metadata"]) for d in docs_data]


def _has_cached_docs(ticker: str) -> bool:
    return os.path.exists(_docs_cache_path(ticker))


def ingest(ticker: str, result: dict, limit: int = 12):
    collection = _get_chroma_collection(ticker)
    has_vector_cache = collection.count() > 0
    has_doc_cache = _has_cached_docs(ticker)

    if has_doc_cache and has_vector_cache:
        # Full cache hit — load everything from disk
        yield _progress(10, "Loading cached data...")
        yield _sse("System", "Loading cached documents from disk")
        documents = _load_documents(ticker)
        yield _sse("System", f"Loaded {len(documents)} cached documents", "sub")
        yield _progress(30)

        vector_index = load_vector_index(ticker)
        yield _sse("System", "Loaded vector index from ChromaDB cache", "sub")
        yield _progress(60)

    else:
        # No cache — full ingestion
        yield _progress(5, "Connecting to SEC EDGAR...")

        cik = str(cik_number(ticker))
        filing_list = fetch_filing_list(cik)[:limit]
        yield _sse("EDGAR_Tool", f"Found {len(filing_list)} filings in the last 3 years")
        yield _progress(10)

        filing_htmls = []
        for i, filing in enumerate(filing_list):
            filing_html = fetch_filing_html(filing)
            filing_htmls.append(filing_html)
            yield _sse("Parser", f"Fetched {filing.form} ({filing.filing_date}) — {filing.primary_document}", "sub")
            yield _progress(10 + int((i + 1) / len(filing_list) * 25))

        parsed_filing_htmls = []
        for i, filing_html in enumerate(filing_htmls):
            parsed_filing_html = parse_filing_html(filing_html)
            parsed_filing_htmls.append(parsed_filing_html)
        yield _sse("Parser", f"Parsed and cleaned {len(parsed_filing_htmls)} filings", "sub")
        yield _progress(40)

        documents = []
        for filing, parsed_text in zip(filing_list, parsed_filing_htmls):
            doc = document_from_filing(filing, parsed_text)
            documents.append(doc)
        yield _sse("System", f"Created {len(documents)} documents with metadata")
        yield _progress(45)

        # Save documents to disk for future runs
        _save_documents(ticker, documents)
        yield _sse("System", "Cached documents to disk", "sub")

        yield _sse("System", "Building vector index (embedding chunks)...")
        vector_index = vector_store_index(documents, ticker)
        yield _sse("System", "Vector index built and persisted to ChromaDB", "sub")
        yield _progress(60)

    # Keyword index always rebuilds (fast with SimpleKeywordTableIndex)
    yield _sse("System", "Building keyword index...")
    keyword_table_index = SimpleKeywordTableIndex(nodes=[])
    for i, doc in enumerate(documents):
        yield _sse("System", f"Keyword indexing document {i+1}/{len(documents)}...", "sub")
        keyword_table_index.insert(doc)
    yield _progress(90)

    yield _sse("System", "All indexes ready", "info")

    result["indexes"] = FilingIndexes(
        vector_index=vector_index,
        keyword_table_index=keyword_table_index,
    )
