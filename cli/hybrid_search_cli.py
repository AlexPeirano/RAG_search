import argparse
from lib.hybrid_search import *


def main()->None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize = subparsers.add_parser("normalize", help="Will normalize the query")
    normalize.add_argument("score", nargs='*', type=float, help="scores to be normalized using a min max approach")
    

    weighted_search = subparsers.add_parser("weighted-search", help="weighted search with a mix of BM25 and semantic score")
    
    weighted_search.add_argument("query", type=str, help="search query")
    weighted_search.add_argument("--alpha", type=float, default=0.5, help="control how much each score biases the final score")
    weighted_search.add_argument("--limit", type=int, default=5, help="limits how many outputs")


    args = parser.parse_args()

    match args.command:
        case "normalize":
            result = normalize(args.score)
            for res in result:
                print(f"* {res:.4f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
