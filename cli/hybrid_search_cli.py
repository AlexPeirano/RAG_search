import argparse
from lib.hybrid_search import *

def main()->None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Will normalize the query")
    normalize_parser.add_argument("score", nargs='*', type=float, help="scores to be normalized using a min max approach")
    

    weighted_search = subparsers.add_parser("weighted-search", help="weighted search with a mix of BM25 and semantic score")
    
    weighted_search.add_argument("query", type=str, help="search query")
    weighted_search.add_argument("--alpha", type=float, default=0.5, help="control how much each score biases the final score")
    weighted_search.add_argument("--limit", type=int, default=5, help="limits how many outputs")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="search with the reciprocal rank fusion method")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("-k", type=int, default=60, help="tunable k parameter see rrf formula")
    rrf_search_parser.add_argument("--limit", type=int, default=5, help="limits the number of outputs")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            result = normalize(args.score)
            for res in result:
                print(f"* {res:.4f}")

        case "weighted-search":
            result = call_weighted(args.query, args.alpha, args.limit)
            for i in range(args.limit):
                print(f"{i+1} {result[i]['document']['title']}\n    BM25: {result[i]['keyword_score']}, Semantic: {result[i]['semantic_score']}\n    {result[i]['document']['description']}")

        case "rrf-search":
            result = call_rrf(args.query, args.k, args.limit)
            for i, res in enumerate(result):
                print(f"{i+1} {result[i]['document']['title']}\n    BM25 Rank: {res.get('BM25_rank', '-')}, Semantic Rank: {res.get('semantic_rank', '-')}\n    {result[i]['document']['description']}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
