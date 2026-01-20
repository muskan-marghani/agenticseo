from rank_bm25 import BM25Okapi
import operator
import numpy as np

def tokenize(text):
    """Simple tokenization: convert to lowercase and split by whitespace."""
    return text.lower().split()

def get_bm_similarity(blog_pair, target_blog_query, top_n=3):
    # Lambda to extract content and URLs
    get_contents = lambda data: list(map(lambda x: x["content"], data))
    get_urls = lambda data: list(map(lambda x: x["url"], data))

    blog_list = get_contents(blog_pair)
    url_list = get_urls(blog_pair)

    # Tokenize corpus and query
    tokenized_corpus = [tokenize(doc) for doc in blog_list]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = tokenize(target_blog_query)

    # Get BM25 scores
    # Get BM25 scores
    doc_scores = bm25.get_scores(tokenized_query)  # returns numpy array

    # Convert scores to similarity percentage
    max_score = np.max(doc_scores) if doc_scores.size > 0 else 1  # works with numpy array
    scored_docs = [
    {
        "url": url_list[i],
        "similarity_percent": round((score / max_score) * 100, 2)
    }
    for i, score in enumerate(doc_scores)
    ]
    # Sort descending by similarity
    ranked_docs = sorted(scored_docs, key=operator.itemgetter('similarity_percent'), reverse=True)

    # Return top N results
    return ranked_docs[:top_n]
