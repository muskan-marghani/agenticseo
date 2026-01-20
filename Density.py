# This files works perfectly finefor 2D 

import numpy as np, matplotlib.pyplot as plt, json, joblib
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from scipy.stats import gaussian_kde
from matplotlib.colors import LogNorm

# ------------------- 1. LOAD OLD BLOGS -------------------
def load_blogs(path="blogs.json"):
  
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    blogs = [b["content"] for b in data if "content" in b]
    print(f"Found {len(blogs)} old blogs")
    return blogs

# ------------------- 2. EMBED -------------------
def embed(texts, model_name="all-MiniLM-L6-v2"):
  
    model = SentenceTransformer(model_name)
    emb = model.encode(texts,
                      
                      show_progress_bar=False,
                      normalize_embeddings=True,
                      convert_to_numpy=True)
   
    return emb

# ------------------- 3. REDUCE TO 2D -------------------
def reduce_2d(embeddings):
    
    pca = PCA(n_components=2, random_state=42)
    X2d = pca.fit_transform(embeddings)
    #print(f"2D points → {X2d.shape} | Variance: {pca.explained_variance_ratio_.sum():.2%}")
    return X2d, pca

# ------------------- 4. KDE GLOW -------------------
def kde_glow(X2d, bw=0.3, grid=300):

    kde = gaussian_kde(X2d.T, bw_method=bw)
    x0, x1 = X2d[:,0].min()-1, X2d[:,0].max()+1
    y0, y1 = X2d[:,1].min()-1, X2d[:,1].max()+1
    xx, yy = np.mgrid[x0:x1:grid*1j, y0:y1:grid*1j]
    pos = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(pos).reshape(xx.shape)
    return density, xx, yy,kde

# ------------------- 5. PLOT -------------------
def plot_universe(X2d_old, density, xx, yy,
                  new_2d=None, new_label="NEW BLOG",
                  old_labels=None, max_labels=20, density_at_new =None,itr=0):
    plt.figure(figsize=(12,10))
    plt.imshow(np.rot90(density),
               extent=[xx.min(),xx.max(),yy.min(),yy.max()],
               cmap="plasma", norm=LogNorm(), alpha=0.9)
    plt.colorbar(label="Blog Density", shrink=0.8)

    # old blogs
    plt.scatter(X2d_old[:,0], X2d_old[:,1],
                c="white", s=30, edgecolors="black", linewidth=0.5, alpha=0.9)
    plt.contour(xx, yy, density, levels=10, colors="white", alpha=0.4, linewidths=0.8)

    # labels for first few old blogs
    labels = old_labels or [f"B{i}" for i in range(len(X2d_old))]

    for i, txt in enumerate(labels):
        if i < max_labels:
            plt.annotate(txt, (X2d_old[i,0], X2d_old[i,1]), fontsize=8, alpha=0.8)

    # NEW BLOG (lime star)
    if new_2d is not None:
        plt.scatter(new_2d[0,0], new_2d[0,1],
                    c="lime", s=50, marker="*",
                    edgecolors="black", linewidth=0.5, zorder=10)
        

        plt.annotate(
            f"{new_label}\nDENSITY: {density_at_new}",
            (new_2d[0,0], new_2d[0,1]),
            fontsize=9, fontweight="bold", color="white",
            xytext=(10,10), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.4", fc="black", alpha=0.9)
        )
        
        #plt.annotate(new_label, (new_2d[0,0], new_2d[0,1]),
        #             fontsize=10, fontweight="bold", color="white",
        #             xytext=(8,8), textcoords="offset points",
        #             bbox=dict(boxstyle="round,pad=0.5", fc="black", alpha=0.8))

    plt.title(f"all-MiniLM-L6-v2", fontsize=18, pad=20)
    plt.xlabel("Meaning Axis 1")
    plt.ylabel("Meaning Axis 2")
    plt.grid(False)
    plt.tight_layout()
    plot_name=f"Itr {itr}.png"
    plt.savefig(plot_name, dpi=300, bbox_inches="tight")
    #plt.show()
    
import os

def get_pca(blog_path,Blogs_PCA_path,pca_model_path):

    if os.path.exists(Blogs_PCA_path):
        #You will directly load it
       
        X2d_old = np.load(Blogs_PCA_path)
        pca = joblib.load(pca_model_path)
        

    else:
        #Get data
        old_texts = load_blogs(blog_path)
        
        
        #Embedding
        old_emb= embed(old_texts)
       
        #PCA
        X2d_old, pca = reduce_2d(old_emb)

        #Store it 
        np.save(Blogs_PCA_path, X2d_old)
        print(" Saved 2D embeddings to Blogs_PCA.npy")
        
        joblib.dump(pca, pca_model_path)
        print("Saved PCA model to pca_model_2d.joblib")

    return X2d_old,pca



from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def find_top_similar_2d(new_emb_2d, existing_emb_2d, blog_titles=None, top_k=3):
    """
    Find top_k most similar points to a new 2D PCA embedding.
    
    Args:
        new_emb_2d: np.ndarray of shape (2,) or (1, 2)
        existing_emb_2d: np.ndarray of shape (N, 2)
        blog_titles: list of strings (optional)
        top_k: number of top similar blogs to return
        
    Returns:
        List of dicts sorted by cosine similarity descending
    """
    # Ensure correct shape
    if len(new_emb_2d.shape) == 1:
        new_emb_2d = new_emb_2d.reshape(1, -1)

    # Compute cosine similarity
    sims = cosine_similarity(new_emb_2d, existing_emb_2d)[0]  # shape (N,)

    # Sort in descending order (highest similarity first)
    top_indices = np.argsort(sims)[::-1][:top_k]

    # Prepare results
    results = []
    for i in top_indices:
        title = blog_titles[i] if blog_titles is not None else f"Blog {i}"
        similarity_percent = round(sims[i] * 100, 2)
        results.append({'index': i, 'title': title, 'similarity': similarity_percent})

    print("\nTop similar blogs (in PCA 2D space):")
    for r in results:
        print(f"{r['title']}: {r['similarity']}%")

    return results

def caluculate_kde(blog_path,Blogs_PCA_path,pca_model_path,new_blog,bw,i):


    X2d_old, pca = get_pca(blog_path,Blogs_PCA_path,pca_model_path)

    
    density, xx, yy, kde = kde_glow(X2d_old, bw=bw)
   

    new_emb = embed([new_blog])
    new_2d = pca.transform(new_emb)
    
    #find_top_similar_2d(new_2d,X2d_old)
    density_at_new = kde(new_2d.T)[0]
  

    plot_universe(X2d_old, density, xx, yy,new_2d=new_2d,new_label="MY NEW POST",density_at_new=f"{density_at_new:}",itr=i)
    

    return density_at_new

