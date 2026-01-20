# blog_diversity_visualizer.py
import json
import matplotlib.pyplot as plt
import umap
from sentence_transformers import SentenceTransformer

# ================= 1. Load your blogs =================
def load_blogs(path="blogs.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blogs = []
    titles = []
    for b in data:
        if "content" in b:
            blogs.append(b["content"])
            # Use title if exists, otherwise first 50 chars
            title = b.get("title", b["content"][:50].replace("\n", " ") + "...")
            titles.append(title)
    
    print(f"Found {len(blogs)} old blogs")
    return blogs, titles

# ================= 2. Embed (2025 best model) =================
def embed(texts, model_name="BAAI/bge-small-en-v1.5"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts,
                              batch_size=32,
                              show_progress_bar=True,
                              normalize_embeddings=True,
                              convert_to_numpy=True)
    return embeddings, model

# ================= 3. Main – run everything =================
if __name__ == "__main__":
    # Load data
    blog_texts, blog_titles = load_blogs("blogs.json")
    print("Embedding blogs with BGE-small-en-v1.5...")
    
    # Create embeddings (only once – takes ~2–5 seconds for 12 blogs)
    embeddings, model = embed(blog_texts)
    print("Embeddings created.")
    
    # UMAP reduction to 2D for beautiful plotting
    reducer = umap.UMAP(
        n_neighbors=5,       # perfect for ≤20 blogs
        n_components=2,
        min_dist=0.0,
        metric='cosine',
        random_state=42
    )
    print("Reducing embeddings to 2D with UMAP...")
    umap_2d = reducer.fit_transform(embeddings)
    print("Reduction complete.")
    
    # Plot!
    plt.figure(figsize=(12, 9))
    plt.scatter(umap_2d[:, 0], umap_2d[:, 1], c='deepskyblue', s=120, edgecolors='black', alpha=0.8)
    
    # Add labels (titles or numbers)
    for i, title in enumerate(blog_titles):
        plt.annotate(f"{i+1}", 
                     (umap_2d[i, 0], umap_2d[i, 1]),
                     textcoords="offset points", 
                     xytext=(5, 5), 
                     ha='left',
                     fontsize=10,
                     fontweight='bold')
    
    # Optional: add real titles on hover (only works in Jupyter)
    # If you run this in Jupyter/VS Code, uncomment the next 4 lines:
    # for i, title in enumerate(blog_titles):
    #     plt.annotate(title, (umap_2d[i,0], umap_2d[i,1]),
    #                  alpha=0, fontsize=9)  # invisible until hover
    
    plt.title("Your 12 Blogs in Embedding Space (UMAP + bge-small)", fontsize=16, pad=20)
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\nTip: Blogs that are close together = very similar style/content")
    print("   Blogs that are far apart = genuinely different → perfect for new posts!")