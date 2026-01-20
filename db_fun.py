#This File particulary works for 
#   1. Cleam Vector DB 
#   2. Create Vector DB 
#   3. Add Data Vector DB 
#   4. Define Embedding Function
#   5. Find Similar Dovuments.


import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

def clean_db(db_path="chroma_db", collection_name="wisdomsquare_articles"):
    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection(collection_name)
        return "Worked"
    except Exception as e:
        return "Not Working due to some issue"



def create_and_save_db(db_path="chroma_db", collection_name="wisdomsquare_articles"):
    client = chromadb.PersistentClient(path=db_path)

    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        configuration={}
    )
    return collection




    
def add_docs_and_metadata(collection, data_json,db_path="chroma_db"):

    titles, urls, contents = [], [], []

    for entry in data_json:
        title = entry.get("title", "Untitled").strip()
        url = entry.get("url", "No URL provided").strip()
        content = entry.get("content", "").strip()

        # Skip empty content
        if not content:
            continue

        titles.append(title)
        urls.append(url)
        contents.append(content)

    # Create metadata for each document
    metadatas = [
        {"title": title, "url": url} for title, url in zip(titles, urls)
    ]

    # Add to vector database collection
    collection.add(
        documents=contents,
        metadatas=metadatas,
        ids=[f"doc_{i}" for i in range(len(contents))]
    )

    # Ensure data is flushed to disk
    #collection.persist()
    print(f"Added {len(contents)} documents and persisted collection to '{db_path}'.")

    return collection




def find_similar_texts(collection, query_text, top_n=1):
    results = collection.query(query_texts=[query_text], n_results=top_n)
 

    urls = [meta["url"] for meta in results["metadatas"][0]]
    # Some vector DBs return "distances", others return "scores"
    scores = results.get("distances", results.get("scores"))

    if not scores:
        return [{"url": url, "similarity": "N/A"} for url in urls]

    scores = scores[0]  # Take first query’s scores

    # Convert to similarity % (1 - distance) * 100
    combined = []
    for url, score in zip(urls, scores):
        similarity_percent =score
        combined.append({
            "url": url,
            "similarity_Distance": similarity_percent
        })

    return combined

