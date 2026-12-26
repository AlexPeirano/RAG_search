import os
from pathlib import Path
from lib.keyword_search import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch


class HybridSearch:
    def __init__(self, documents:list[dict])->None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query:str, limit:int)->list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query:str, alpha:float, limit:int=5)->list[dict]:
        bm25 = self._bm25_search(query, 500*limit)
        cosine = self.semantic_search.search_chunks(query, limit*500)

        # bm25 et cosine ne sont pas que des score c'est des list
        bm25_norm = normalize(bm25)
        cosine_norm = normalize(cosine)
         
        
        
    def rrf_search(self, query:str, k:int, limit:int=10)->list[dict]:
        raise NotImplementedError("RRF hybrid search is not implemented yet.")

def normalize(vals:list[float])->list[float]:
    result = []
    if len(vals)>0:
        min_val = min(vals)
        max_val = max(vals)
        if min_val==max_val:
            return [1.0]*len(vals)
        else:
            for val in vals:
                result.append((val-min_val)/(max_val-min_val))
    return result
