import os
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from lib.search_utils import DATA_PATH, load_movies
EMBEDDING_PATH = Path("cache/movie_embeddings.npy")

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
