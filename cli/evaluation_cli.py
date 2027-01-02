import argparse
import json
from pathlib import Path
from lib.hybrid_search import call_rrf

GOLDEN_PATH = Path("data/golden_dataset.json")

def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
            "--limit",
            type=int,
            default=5,
            help="Number of results to evaluate (k for precision@k, recall@k)",
            )
    args = parser.parse_args()
    limit = args.limit

    with open(GOLDEN_PATH, 'r') as f:
        golden_data = json.load(f)

    test_cases = golden_data['test_cases']
    print(f"k={limit}")
    for i, test_case in enumerate(test_cases):
        result = call_rrf(test_case['query'], 60, limit)
        relevant_docs = test_case['relevant_docs']
        counter = 0
        titles = []
        for res in result:
            doc = res['document']
            titles.append(doc['title'])
        for title in titles:
            if title in relevant_docs:
                counter += 1
        precision = counter/len(titles)
        recall = counter/len(relevant_docs)
        f1 = 2 * (precision*recall) / (precision + recall)
        print(f"- Query: {test_case['query']}\n    - Precision@{limit}: {precision:.4f}\n    - Recall@{limit}: {recall:.4f}\n    - F1 Score: {f1:.4f}\n    Retrieved: {', '.join(titles)}\n    Relevant: {', '.join(relevant_docs)}") 


if __name__ == "__main__":
    main()
