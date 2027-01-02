import os
from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from .search_utils import load_movies, DATA_PATH

class HybridSearch:
    def __init__(self, documents:list[dict])->None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        self.map = {d["id"]: d for d in self.documents}

    def _bm25_search(self, query:str, limit:int)->list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query:str, alpha:float, limit:int=5)->list[dict]:
        # dict keys=doc_ids values = scores 
        bm25 = self._bm25_search(query, 500*limit)
        # list de dict avec (id, title, document et score)
        cosine = self.semantic_search.search_chunks(query, limit*500)

        # bm25 et cosine ne sont pas que des score c'est des list
        bm25_scores = normalize(list(bm25.values()))
        bm25 = dict(zip(bm25.keys(), bm25_scores))
        
        cosine_scores = normalize([res["score"] for res in cosine])
        for res, score in zip(cosine, cosine_scores):
            res["score"] = score
        # doc ids to scores (bm25, semantic, hybrid)
        id_to_doc = {}
        for k, v in bm25.items():
            if k not in id_to_doc:
                id_to_doc[k] = {"document": self.map[k],
                                "keyword_score": v,
                                "semantic_score": 0.0,
                                "hybrid_score": alpha*v
                                }
            else:
                id_to_doc[k]["keyword_score"] = v
                id_to_doc[k]["hybrid_score"] += alpha*v 

        for res in cosine:
            if res['id'] not in id_to_doc:
                id_to_doc[res['id']] = {"document": self.map[res['id']],
                                        "keyword_score": 0,
                                        "semantic_score": res['score'],
                                        "hybrid_score": (1-alpha)*res['score']
                                        }
            else:
                id_to_doc[res['id']]['semantic_score'] = res['score']
                id_to_doc[res['id']]['hybrid_score'] += (1-alpha)*res['score']

        sorted_dict = sorted(id_to_doc.values(), key=lambda d: d['hybrid_score'], reverse=True)

        return sorted_dict
        
        
    def rrf_search(self, query:str, k:int, limit:int=10)->list[dict]:
        bm25 = self._bm25_search(query, 500*limit)
        cosine = self.semantic_search.search_chunks(query, limit*500)
        id_to_ranks = {}
        for i, doc_id in enumerate(bm25, start=1):
            if doc_id  not in id_to_ranks:
                id_to_ranks[doc_id] = {"document": self.map[doc_id],
                                       "BM25_rank": i
                                       }

        for i, res in enumerate(cosine, start=1):
            if res['id'] not in id_to_ranks:
                id_to_ranks[res['id']] = {"document": self.map[res["id"]],
                                         "semantic_rank": i
                                         }
            else:
                id_to_ranks[res["id"]]["semantic_rank"] = i

        for entry in id_to_ranks.values():
            entry["rrf"] = 0.0
            if "BM25_rank" in entry:
                entry["rrf"] += rrf_score(entry["BM25_rank"], k)
            if "semantic_rank" in entry:
                entry["rrf"] += rrf_score(entry["semantic_rank"], k)

        sorted_dict = sorted(id_to_ranks.values(), key=lambda d: d['rrf'], reverse=True)
        return sorted_dict[:limit] 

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

def call_weighted(query:str, alpha:float=0.5, limit:int=5):
    movies = load_movies(DATA_PATH)
    instance = HybridSearch(movies)
    return instance.weighted_search(query, alpha, limit)

def call_rrf(query:str, k:int, limit:int=10):
    movies = load_movies(DATA_PATH)
    instance = HybridSearch(movies)
    return instance.rrf_search(query, k, limit)


def rrf_score(rank:int, k:int=60)->float:
    return 1 / (k + rank) 

def summarize(results):
    return [(r['document']['title'], round(r['rrf'], 4)) for r in results]
