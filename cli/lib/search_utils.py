import json
import string

STOP_WORDS_PATH = "data/stopwords.txt"

def search_util(PATH:str, query: str) -> list[str]:
    with open(PATH, 'r') as f:
        movie_data = json.load(f)

    query = query.translate(str.maketrans('', '', string.punctuation)).lower()
    queries = tokenization(query.lower())
    result = []
    movies = movie_data['movies']


    for token in queries:
        if token not in stop_words:
            for i in range(len(movies)):
                title_tokens = tokenization(movies[i]['title'].translate(str.maketrans('', '', string.punctuation)).lower())
                for title_token in title_tokens:
                    if (token in title_token) and (title_token not in stop_words):
                        if movies[i]['title'] not in result:
                            result.append(movies[i]['title'])


    if len(result) > 5:
        for j in range(5):
            print(f"{j+1}. {result[j]}")
    else:
        for j in range(len(result)):
            print(f"{j+1}. {result[j]}")

    return result[:5]


def tokenization(query: str) -> list[str]:
    tokens = query.split()
    return tokens

# returns a list of unuseful tokens to remove before the search
def filter_tokens(stop_words_path: str)->list[str]:
    with open(stop_words_path) as f:
        lines = f.read().splitlines()
        lines = [i.lower() for i in lines]
    return lines

stop_words = filter_tokens(STOP_WORDS_PATH)
