import argparse
from lib.semantic_search import *
from lib.search_utils import DATA_PATH, load_movies

def main()->None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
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
    
    chunk_parser = subparsers.add_parser("chunk", help="Will chunk the input query")
    chunk_parser.add_argument("query", type=str, help="Chunk query")
    chunk_parser.add_argument("--chunk-size", type=int, default=200, help="Chunk query size")
    chunk_parser.add_argument("--overlap", type=int, default=0, help="overlap between chunks")

    semantic_chunk = subparsers.add_parser("semantic-chunk", help="Will semantically chunk the input query")
    semantic_chunk.add_argument("query", type=str, help="query to be chunked")
    semantic_chunk.add_argument("--max-chunk-size", type=int, default=4, help="max chunk size")
    semantic_chunk.add_argument("--overlap", type=int, default=0, help="overlap between chunks")

    embed_chunk_parser = subparsers.add_parser("embed-chunks", help="will embed the chunks from movie data")

    search_chunked = subparsers.add_parser("search-chunked", help="search for the best chunk")
    search_chunked.add_argument("query", type=str, help="Search query")

    search_chunked.add_argument("--limit", type=int, default=5, help="limit for the number of result")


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
        case "chunk":
            chunk_split(args.query, args.chunk_size, args.overlap)
        case "semantic-chunk":
            result = semantic_chunker(args.query, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.query)} characters")
            for i in range(len(result)):
                print(f"{i+1}. {result[i]}")
        case "embed-chunks":
            documents = load_movies(DATA_PATH)
            instance = ChunkedSemanticSearch()
            embeddings = instance.load_or_create_chunk_embeddings(documents)
            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search-chunked":
            documents = load_movies(DATA_PATH)
            instance = ChunkedSemanticSearch()
            embeddings = instance.load_or_create_chunk_embeddings(documents)
            result = instance.search_chunks(args.query, args.limit)
            for i, res in enumerate(result):
                print(f"\n{i+1}. {res['title']} (score: {res['score']:.4f})")
                print(f"   {res['document']}...")
            
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
