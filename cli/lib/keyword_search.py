import pickle
from pathlib import Path
from .search_utils import tokenization, load_movies, DATA_PATH
from collections import Counter

class InvertedIndex():
    def __init__(self): 
        self.index = {}
        self.docmap = {}
        # contains Counter objects
        self.term_frequencies = {}

    def __add_document(self, doc_id: int, text: str):
        tokens = tokenization(text)
        for token in tokens:
            if token not in self.index:  
                self.index[token] = {doc_id}
            else:
                self.index[token].add(doc_id)
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = Counter()
        for token in tokens:
            self.term_frequencies[doc_id][token] += 1
        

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

    def get_tf(self, doc_id:str, term:str)->int:
        return self.term_frequencies[doc_id][term]


def build_command():
    invertedindex = InvertedIndex()
    invertedindex.build()
    invertedindex.save()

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


