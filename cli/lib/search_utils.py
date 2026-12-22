import json
import string
from nltk.stem import PorterStemmer
STOP_WORDS_PATH = "data/stopwords.txt"
DATA_PATH = 'data/movies.json'
CACHE_DIR = 'cache'

def tokenization(query: str) -> list[str]:
    query = query.translate(str.maketrans('', '', string.punctuation)).lower()
    stemmer = PorterStemmer()
    tokens = query.split()
    tokens = [stemmer.stem(i) for i in tokens if i not in stop_words]
    return tokens

# returns a list of unuseful tokens to remove before the search
def filter_tokens(stop_words_path: str)->list[str]:
    with open(stop_words_path) as f:
        lines = f.read().splitlines()
        lines = [i.lower().translate(str.maketrans('', '', string.punctuation)) for i in lines]
    return lines

stop_words = filter_tokens(STOP_WORDS_PATH)


def load_movies(movie_path: str)->list[str]:
    with open(movie_path, 'r') as f:
        movie_data = json.load(f)
    return movie_data['movies']

def term_tokenizer(term:str)->str:
    token = tokenization(term)
    if len(token)>1:
        raise Exception('should only return one token')
    return token[0]

if __name__ == "__main__":
    movies = load_movies(DATA_PATH)
    for i in range(5):
        print(movies[i]['id'], movies[i]['title'])
    print(type(movies[0]))
