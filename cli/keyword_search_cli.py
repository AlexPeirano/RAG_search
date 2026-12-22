import argparse
import math
from lib.keyword_search import InvertedIndex, build_command, search_util, bm25_idf_command, bm25_tf_command
from lib.search_utils import term_tokenizer
from lib.constants import *


def main()->None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser("tf", help="Return the frequency of a token in a particular doc ID")
    tf_parser.add_argument("doc_id", type=int, help="doc id query")
    tf_parser.add_argument("term", type=str, help="token query")

    idf_parser = subparsers.add_parser("idf", help="inverse document frequency")
    idf_parser.add_argument("term", type=str, help="token query")

    tfidf_parser = subparsers.add_parser("tfidf", help="TF*IDF")
    tfidf_parser.add_argument("doc_id", type=int, help="doc id")
    tfidf_parser.add_argument("term", type=str, help="token query")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter")

    bm25search_parser = subparsers.add_parser(
            "bm25search", help="Search movies using the full BM25 scoring"
            )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("--limit", type=int, default=5, help="Display the limit best result")

    subparsers.add_parser("build", help="Build the inverted index")
    args = parser.parse_args()


    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            result = search_util("data/movies.json", args.query)
            for res in result:
                print(res['title'], res['id'])
        case "build":
            build_command()
        case "tf":
            token = term_tokenizer(args.term)
            inv_index = InvertedIndex()
            inv_index.load()
            tf = inv_index.get_tf(args.doc_id, token)
            print(tf)
        case "idf":
            inv_index = InvertedIndex()
            inv_index.load()
            token = term_tokenizer(args.term)
            term_match_doc_count = len(inv_index.index[token])
            if term_match_doc_count == 0:
                raise Exception('no document found')
            total_doc_count = len(inv_index.docmap)
            idf = math.log((total_doc_count+1)/(term_match_doc_count+1))
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            inv_index = InvertedIndex()
            inv_index.load()
            token = term_tokenizer(args.term)
            tf = inv_index.get_tf(args.doc_id, token)
            term_match_doc_count = len(inv_index.index[token])

            if term_match_doc_count == 0:
                raise Exception('no document found')
            total_doc_count = len(inv_index.docmap)
            idf = math.log((total_doc_count+1)/(term_match_doc_count+1))
            tf_idf = tf*idf

            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")

        case "bm25idf":
            bm25idf = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")
        case "bm25tf":
            bm25_tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25_tf:.2f}")

        case "bm25search":
            inv_index = InvertedIndex()
            inv_index.load()
            result = inv_index.bm25_search(args.query, args.limit)
            res_str = ""
            for i, (doc_id, score) in enumerate(result.items(), start=1):
                title = inv_index.docmap[doc_id]['title']
                print(f"{i}. ({doc_id}) {title} - Score: {score:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
    
