import pickle
import os
import math
from pathlib import Path
from lib.search_utils import tokenization, load_movies, DATA_PATH, term_tokenizer, CACHE_DIR
from collections import Counter
from lib.constants import *

class InvertedIndex():
    def __init__(self): 
        self.index = {}
        self.index_path = Path("cache/index.pkl")
        self.docmap = {}
        # contains Counter objects
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")
    
    def __add_document(self, doc_id: int, text: str):
        tokens = tokenization(text)
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.index:  
                self.index[token] = {doc_id}
            else:
                self.index[token].add(doc_id)
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        for token in tokens:
            self.term_frequencies[doc_id][token] += 1
        
    def __get_avg_doc_length(self)->float:
        mean = 0
        size = 0
        if len(self.doc_lengths) == 0:
            return 0.0
        for length in self.doc_lengths.values():
            mean += length
            size += 1
        return mean/size


    def get_documents(self, term: str)->list:
        return sorted(self.index.get(term, set()))

    def build(self):
        movies = load_movies(DATA_PATH)
        for movie in movies:
            concat = f"{movie['title']} {movie['description']}"
            self.__add_document(movie['id'], concat)
            self.docmap[movie['id']] = movie

    def save(self):
        # wb -> write (créer le fichier si il n'existe pas et écrase si il existe) binary (car pickle écrit des octets)
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)


    def load(self):
        index_path = Path("cache/index.pkl")
        docmap_path = Path("cache/docmap.pkl")
        term_frequencies_path = Path("cache/term_frequencies.pkl")

        if index_path.is_file():
            with open(index_path, "rb") as f:
                self.index = pickle.load(f)
        else:
            raise Exception('file path does not exist')
        if docmap_path.is_file():
            with open(docmap_path, "rb") as f:
                self.docmap = pickle.load(f) 
        else:
            raise Exception("file path does not exist")
        if term_frequencies_path.is_file():
            with open(term_frequencies_path, "rb") as f:
                self.term_frequencies = pickle.load(f)
        else:
            raise Exception("file path does not exist")

        if Path(self.doc_lengths_path).is_file():
            with open(self.doc_lengths_path, 'rb') as f:
                self.doc_lengths = pickle.load(f)
        else:
            raise Exception('doc_lengths.pkl not found')
    def get_tf(self, doc_id:str, term:str)->int:
        return self.term_frequencies[doc_id][term]

    def get_bm25_idf(self, term:str)->float:
        # N et Df
        if term in self.index:
            df = len(self.index[term])
            N = len(self.docmap)
            return math.log((N - df + 0.5) / (df + 0.5) + 1)
        else:
            return 0.0

    def get_bm25_tf(self, doc_id:int, term:str, k1:float=BM25_K1, b:float=BM25_B)->float:
        av_length = self.__get_avg_doc_length()
        if doc_id in self.doc_lengths:
            doc_length = self.doc_lengths[doc_id]
            length_norm = 1 - b + b * (doc_length / av_length)
            tf = self.get_tf(doc_id, term)
            saturated_tf = (tf * (k1 + 1)) / (tf + k1 * length_norm)
            return saturated_tf
        else:
            return 0.0 

    def bm25(self, doc_id:str, term:str)->float:
        tf = self.get_bm25_tf(doc_id, term)
        idf = self.get_bm25_idf(term)
        return tf * idf

    def bm25_search(self, query:list[str], limit:int=5)->list[str]:
        tokens = tokenization(query)
        # maps doc_id to total bm25 score
        scores = {}
        for doc in self.docmap:
            doc_id = self.docmap[doc]['id']
            running_total = 0
            for token in tokens:
                running_total += self.bm25(doc_id, token)
            scores[doc_id] = running_total
        scores = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
        return dict(list(scores.items())[:limit]) 

def build_command():
    invertedindex = InvertedIndex()
    invertedindex.build()
    invertedindex.save()

def bm25_idf_command(term:str)->float:
    inv_index = InvertedIndex()
    inv_index.load()
    token = term_tokenizer(term)
    bm25_idf = inv_index.get_bm25_idf(token)
    return bm25_idf

def bm25_tf_command(doc_id:str, term:str, k1:float=BM25_K1, b:float=BM25_B)->float:
    inv_index = InvertedIndex()
    inv_index.load()
    token = term_tokenizer(term)
    saturated_tf = inv_index.get_bm25_tf(doc_id, token, k1, b)
    return saturated_tf

def search_util(PATH:str, query: str) -> list[str]:
    queries = tokenization(query)
    result = []
    inv_index = InvertedIndex()
    inv_index.load()

    for token in queries:
        for doc_id in inv_index.get_documents(token):
            if len(result)>=5:
                break
            result.append(inv_index.docmap[doc_id])
        if len(result) >= 5:
            break
    return result


