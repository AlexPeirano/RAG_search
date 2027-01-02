import argparse
import logging
from lib.hybrid_search import *
from test_llm import *

def main()->None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    logger = logging.getLogger(__name__)
    logging.basicConfig(filename='logs.log',
                        encoding='utf-8', level=logging.INFO)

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
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"],help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str,
                                    choices=["individual", "batch", "cross_encoder"],help="Query enhancement method")
    rrf_search_parser.add_argument("--debug", action="store_true",
                                   help="log debug info to logs.log")
    rrf_search_parser.add_argument("--evaluate", action="store_true")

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
            if args.debug:
                logger.info("original query: %s", args.query)
            candidate_limit = args.limit
            if args.rerank_method in ["individual", "batch", "cross_encoder"]:
                candidate_limit *= 5

            if args.enhance is None:
                result = call_rrf(args.query, args.k, candidate_limit)
                if args.debug:
                    logger.info("rrf: %s", summarize(result))

            elif args.enhance == "spell":
                ENHANCED_QUERY = enhance_query(args.query)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{ENHANCED_QUERY}'\n")
                result = call_rrf(ENHANCED_QUERY, args.k, candidate_limit)
                if args.debug:
                    logger.info("Query after enhancements: %s", ENHANCED_QUERY)
                    logger.info("rrf: %s", summarize(result))

            elif args.enhance == "rewrite":
                ENHANCED_QUERY = enhance_query_rewrite(args.query)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{ENHANCED_QUERY}'\n")
                result = call_rrf(ENHANCED_QUERY, args.k, candidate_limit)
                if args.debug:
                    logger.info("Query after enhancements: %s", ENHANCED_QUERY)
                    logger.info("rrf: %s", summarize(result))

            elif args.enhance == "expand":
                expansion = enhance_query_expand(args.query)
                ENHANCED_QUERY = f"{args.query} {expansion}"
                result = call_rrf(ENHANCED_QUERY, args.k, candidate_limit)
                if args.debug:
                    logger.info("Query after enhancements: %s", ENHANCED_QUERY)
                    logger.info("rrf: %s", summarize(result))
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{ENHANCED_QUERY}'\n")

            if args.rerank_method == 'individual':
                print(f"Re-ranking top {len(result)} results using {args.rerank_method} method...")
                result = individual_query(args.query, result)

            print(f"Reciprocal Rank Fusion Results for '{args.query}' (k={args.k}):\n")

            if args.rerank_method == 'batch':
                print(f"Re-ranking top {len(result)} results using {args.rerank_method} method...")
                result = batch_query(args.query, result)

            if args.rerank_method == 'cross_encoder':
                print(f"Re-ranking top {len(result)} results using {args.rerank_method} method...")
                result = cross_encode(args.query, result)

            if not args.evaluate:
                print(f"Reciprocal Rank Fusion Results for '{args.query}' (k={args.k}):\n")
                if args.debug:
                    logger.info("Final results: %s", summarize(result[:args.limit]))
                for i, res in enumerate(result[:args.limit], start=1):
                    print(f"{i}. {res['document']['title']}")
                    if args.rerank_method == "individual":
                        print(f"    Re-rank Score: {res['llm_score']:.3f}/10")
                    if args.rerank_method =="batch":
                        print(f"    Re-rank Rank: {res['llm_rank']}")
                    print(f"    BM25 Rank: {res.get('BM25_rank', '-')}, Semantic Rank: {res.get('semantic_rank', '-')}")
                    print(f"    {res['document']['description']}")
            if args.evaluate:
                result = llm_evaluation(args.query, result)
                for i, res in enumerate(result):
                    print(f"{i+1}. {res['document']['title']}: {res['llm_eval']}/3")
            
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
