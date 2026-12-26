import os
import re
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from lib.search_utils import DATA_PATH, load_movies

EMBEDDING_PATH = Path("cache/movie_embeddings.npy")
CHUNK_EMBEDDING_PATH = Path("cache/chunk_embeddings.npy")
CHUNK_META_DATA_PATH = Path("cache/chunk_metadata.json")


class SemanticSearch():
    def __init__(self, model_name:str="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self, text:str):
        if text == "" or text.isspace():
            raise ValueError("string is empty")
        embedding = self.model.encode([text])
        return embedding[0]

    def build_embeddings(self, documents:list[dict]):
        self.documents = documents
        doc_list = []
        for document in documents:
            self.document_map[document['id']] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        self.embeddings = self.model.encode(doc_list, show_progress_bar=True)
        np.save(EMBEDDING_PATH, self.embeddings)
        return self.embeddings
                              
    def load_or_create_embeddings(self, documents):
        self.documents = documents
        doc_list = []
        for document in documents:
            self.document_map[document['id']] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        if os.path.exists(EMBEDDING_PATH):
            self.embeddings = np.load(EMBEDDING_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query:str, limit:int)->list[dict]:
        result = []
        if not EMBEDDING_PATH.is_file():
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        embedding = self.generate_embedding(query)
        for i in range(len(self.embeddings)):
            similarity = cosine_similarity(embedding, self.embeddings[i])
            result.append((similarity, self.documents[i]))
        sorted_result = sorted(result, key=lambda tup: tup[0], reverse=True)
        res = sorted_result[:limit]
        final_res = []
        for score, doc in res:
            final_res.append({
                "score": score,
                "title": doc["title"],
                "description": doc["description"]
                })
        return final_res

        
class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name:str="all-MiniLM-L6-v2")->None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents:list[dict])->np.ndarray:
        self.documents = documents
        doc_list = []
        for document in documents:
            self.document_map[document['id']] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        chunk_list = []
        metadata = []
        for idx, document in enumerate(documents):
            if document['description'] == "":
                continue
            liste = semantic_chunker(document['description'], 4, 1)
            for i, chunk in enumerate(liste):
                chunk_list.append(chunk)
                metadata.append({'movie_idx': idx,
                                 'chunk_idx': i,
                                 'total_chunks': len(liste)
                                 })

        self.chunk_embeddings = self.model.encode(chunk_list, show_progress_bar=True)
        self.chunk_metadata = metadata
        np.save(CHUNK_EMBEDDING_PATH, self.chunk_embeddings)
        with open(CHUNK_META_DATA_PATH, 'w') as f:
            json.dump({"chunks": metadata, "total_chunks": len(chunk_list)}, f, indent=2)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents:list[dict])->np.ndarray:
        self.documents = documents
        doc_list = []
        for document in documents:
            self.document_map[document['id']] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        if os.path.exists(CHUNK_EMBEDDING_PATH) and os.path.exists(CHUNK_META_DATA_PATH):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDING_PATH)
            with open(CHUNK_META_DATA_PATH) as f:
                self.chunk_metadata = json.load(f)["chunks"]
            return self.chunk_embeddings
        else:
            return self.build_chunk_embeddings(documents)

    def search_chunks(self, query:str, limit:int=10):
        query_embedding = self.generate_embedding(query)
        chunk_score = []
        for i, chunk in enumerate(self.chunk_embeddings):
            sim = cosine_similarity(chunk, query_embedding)
            chunk_score.append({"chunk_idx":i,
                                "movie_idx": self.chunk_metadata[i]['movie_idx'],
                                "score": sim
                                })
        idx_to_score = {}
        for chunk in chunk_score:
            if chunk["movie_idx"] not in idx_to_score or chunk["score"]>idx_to_score[chunk["movie_idx"]]:
                idx_to_score[chunk["movie_idx"]] = chunk["score"]
        sorted_scores = sorted(idx_to_score.items(), key=lambda item: item[1], reverse=True)
        result = []
        for movie_idx, score in sorted_scores[:limit]:
            doc = self.documents[movie_idx]
            result.append({"id": doc["id"],
                           "title": doc["title"],
                           "document": doc["description"][:100],
                           "score": round(score, 3)
                           })
        return result




def semantic_search(query:str, limit:int):
    instance = SemanticSearch()
    documents = load_movies(DATA_PATH)
    instance.load_or_create_embeddings(documents)
    res = instance.search(query, limit)
    for i in range(len(res)):
        print(f"{i+1}. {res[i]['title']} (score: {res[i]['score']})\n {res[i]['description']}")

def embed_text(text:str):
    instance = SemanticSearch()
    embedding = instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def embed_query_text(query:str):
    instance = SemanticSearch()
    embedding = instance.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def verify_embeddings():
    instance = SemanticSearch()
    documents = load_movies(DATA_PATH)
    embeddings = instance.load_or_create_embeddings(documents)
    print(f"Number of docs: {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def verify_model():
    semantic = SemanticSearch()
    print(f"Model loaded: {semantic.model}")
    print(f"Max sequence length: {semantic.model.max_seq_length}")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray)->float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def chunk_split(text:str, n:int, overlap:int):
    split = text.split()
    result = []
    for i in range(0, len(split), n):
        if i<overlap:
            result.append(" ".join(split[i:i+n]))
        else:
            result.append(" ".join(split[i-overlap:i+n]))

    print(f"Chunking {len(text)} characters")
    for i in range(len(result)):
        print(f"{i+1}. {result[i]}")

def semantic_chunker(text:str, max_chunk_size:int=4, overlap:int=0)->list[str]:
    text = text.strip()
    if len(text) == 0:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences)==1 and not sentences[0].endswith((".", "!", "?")):
        sentences = [text]

    result = []
    step = max_chunk_size - overlap
    for i in range(0, len(sentences), step):
        res = " ".join(sentences[i:i+max_chunk_size])
        res = res.strip()
        if len(res)>0:
            result.append(res)
        else:
            break
        if i + max_chunk_size >= len(sentences):
            break
    return result





