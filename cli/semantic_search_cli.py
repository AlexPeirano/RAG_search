import argparse
from lib.semantic_search import *

def main()->None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    parser.print_help()
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    verify_parser = subparsers.add_parser("verify", help="verify which model is being loaded")

    embed_text_parser = subparsers.add_parser("embed-text", help="embed the input text")
    embed_text_parser.add_argument("query", type=str, help="Search query")

    verify_embedding_parser = subparsers.add_parser("verify-embeddings", help="to verify if the embeddings are correctly built")
    
    embed_query_parser = subparsers.add_parser("embed-query", help="will embed the provided input")
    embed_query_parser.add_argument("query", type=str, help="Query that will be embedded")
    
    search_parser = subparsers.add_parser("search", help="full semantic search")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, default=5, help="Search query")
    

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.query)
        case "verify-embeddings":
            verify_embeddings()
        case "embed-query":
            embed_query_text(args.query)
        case "search":
            semantic_search(args.query, args.limit)

if __name__ == "__main__":
    main()
