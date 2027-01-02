import os
import json
import time
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from sentence_transformers import CrossEncoder

load_dotenv()
api_key = os.environ.get("OPEN_ROUTER_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        )



def enhance_query(query:str):
    messages = [{
        "role": "user",
        "content": f"Fix any spelling errors in the user-provided movie search query below.\nCorrect only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.\nPreserve punctuation and capitalization unless a change is required for a typo fix.\nIf there are no spelling errors, or if you're unsure, output the original query unchanged.\nOutput only the final query text, nothing else.\nUser query: '{query}'"
        }]

    completion = client.chat.completions.create(
            model="openrouter/free",
            messages=messages
            )
    return completion.choices[0].message.content

def enhance_query_rewrite(query:str):
    messages = [{"role":"user",
                 "content": f"""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""}]

    completion = client.chat.completions.create(
            model="openrouter/free",
            messages=messages
            )
    return completion.choices[0].message.content

def enhance_query_expand(query:str):
    messages = [{"role":"user",
                 "content": f"""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""}]

    completion = client.chat.completions.create(
            model="openrouter/free",
            messages=messages
            )
    return completion.choices[0].message.content

def individual_query(query: str, results: list[dict]) -> list[dict]:
    for i, res in enumerate(results):
        if i > 0:
            time.sleep(3)
        movie = res["document"]
        messages = [{"role": "user",
                     "content": f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {movie.get("title", "")} - {movie.get("description", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""}]
        completion = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
        )
        content = completion.choices[0].message.content
        try:
            res["llm_score"] = float((content or "").strip())
        except ValueError:
            res["llm_score"] = 0.0  # réponse non numérique

    return sorted(results, key=lambda r: r["llm_score"], reverse=True)

def batch_query(query: str, results: list[dict]) -> list[dict]:
    messages = [{"role": "user",
                 "content": f"""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
                 {results}
Return the movie IDs in order of relevance, best match first.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not use a ```json code block.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""}]
    completion = client.chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )
    content = completion.choices[0].message.content
    parsed = json.loads(content)
    ranks = {doc_id: rank for rank, doc_id in enumerate(parsed, start=1)}
    for res in results:
        res["llm_rank"] = ranks.get(res["document"]["id"], len(results)+1)
    return sorted(results, key=lambda r: r["llm_rank"])

def cross_encode(query:str, results:list[dict]):
    # list of list containing: query, title, document summary (str)
    pairs = []
    for res in results:
        doc = res["document"]
        pairs.append([query, f"{doc.get('title', '')} - {doc.get('description', '')}"])
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2", device="cpu")
    # `predict` returns a list of numbers, one for each pair
    scores = cross_encoder.predict(pairs)
    
    for res, i in zip(results, scores):
        res["CE_score"] = i
    return sorted(results, key=lambda r: r["CE_score"], reverse=True)


def llm_evaluation(query:str, result:list):
    formatted_results = [f"{r['document']['title']} {r['document']['description']}" for r in result]
    messages = [{"role": "user",
                "content": f"""Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""
                 }]

    completion = client.chat.completions.create(
            model="openrouter/free",
            messages=messages)
    content = completion.choices[0].message.content
    parsed = json.loads(content)
    for (i, res), score in zip(enumerate(result), parsed):
        res["llm_eval"] = score
    return result
