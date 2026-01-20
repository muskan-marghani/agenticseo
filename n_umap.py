# blog_diversity_visualizer_with_new.py
import json
import matplotlib.pyplot as plt
import umap
from sentence_transformers import SentenceTransformer

# ================= 1. Load old blogs =================
def load_blogs(path="blogs.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    blogs = []
    titles = []
    for b in data:
        if "content" in b:
            blogs.append(b["content"])
            title = b.get("title", b["content"][:60].replace("\n", " ") + "...")
            titles.append(title)
    
    print(f"Found {len(blogs)} old blogs")
    return blogs, titles

# ================= 2. Embed =================
def embed(texts, model_name="BAAI/bge-small-en-v1.5"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts,
                              batch_size=32,
                              show_progress_bar=True,
                              normalize_embeddings=True,
                              convert_to_numpy=True)
    return embeddings, model

# ================= 3. YOUR NEW BLOG AS A STRING =================
NEW_BLOG_TEXT = """
  The Evolution of Commercial Christmas Trees: From PVC to PE Materials
The holiday season brings with it a magical transformation of public spaces, from bustling shopping malls to elegant hotel lobbies, all adorned with festive decorations. At the heart of many of these displays stands the majestic commercial Christmas tree. But have you ever stopped to consider how these impressive, long-lasting trees have evolved over the years? The journey from simple PVC to sophisticated PE materials marks a significant leap in durability, aesthetics, and safety for commercial Christmas trees.

The Reign of PVC: A Practical Beginning
For many years, PVC (polyvinyl chloride) was the go-to material for artificial Christmas trees, both for homes and commercial settings. PVC needles are created by cutting thin sheets of PVC into strips, which are then twisted around a wire. This method offered a practical and cost-effective solution for creating lush, full-looking trees.

Advantages of PVC Trees:

Affordability: PVC trees were generally less expensive to produce, making them an accessible option for businesses and individuals.

Fullness: The way PVC needles are constructed allows for a very dense and full appearance, which can be visually appealing.

Durability (for a time): While not as durable as modern PE, PVC trees were a significant improvement over natural trees in terms of longevity and reusability.

However, PVC trees also came with their limitations, especially for commercial applications where trees are subjected to repeated assembly, disassembly, and storage. Over time, PVC needles can become brittle, fade, and even shed.

The Rise of PE: A New Era of Realism and Durability
Enter PE (polyethylene) plastic, a game-changer in the world of artificial Christmas trees. PE trees are crafted using an injection-molding process where liquid plastic is poured into molds designed to mimic the exact shape, texture, and even color variations of real tree needles. This revolutionary technique has allowed manufacturers to create commercial Christmas trees that are astonishingly realistic.

Advantages of PE Trees for Commercial Use:

Unrivaled Realism: The injection-molding process allows for incredible detail, making PE needles look and feel remarkably like their natural counterparts. This creates a much more authentic and luxurious display.



Superior Durability: PE material is much more flexible and resilient than PVC. This means PE trees can withstand years of rigorous commercial use, including repeated setup and takedown, without showing significant wear and tear. This translates to a better return on investment for businesses.

Enhanced Fire Resistance: For commercial spaces, safety is paramount. Many PE trees are treated with fire-resistant coatings, offering an additional layer of protection and peace of mind.

Color Fastness: PE needles are far more resistant to fading, ensuring that your commercial Christmas tree maintains its vibrant appearance season after season.

The Hybrid Approach: Combining the Best of Both Worlds
While 100% PE trees offer the ultimate in realism and durability, many commercial Christmas trees today utilize a hybrid design. This often means that the outer, most visible branches are made from PE for maximum realism, while the inner branches, which provide fullness and support, are made from PVC. This approach allows for a beautiful, realistic appearance at a more accessible price point.

Beyond Materials: The Advent of LED Pre-Lit Trees
Beyond the evolution of materials, another significant advancement in commercial Christmas trees is the widespread adoption of LED pre-lit designs. These trees come with integrated LED lights, offering numerous benefits:

Energy Efficiency: LED lights consume significantly less energy than traditional incandescent bulbs, leading to lower electricity bills for businesses.

Longevity: LED lights last much longer, reducing the need for frequent bulb replacements.

Cool to the Touch: LEDs produce very little heat, making them safer for public spaces and reducing the risk of fire.

Variety of Effects: Modern LED pre-lit trees often offer various lighting modes, from steady warm white to multi-color dazzling displays, allowing businesses to customize their ambiance.
"""

# ================= 4. MAIN =================
if __name__ == "__main__":
    # Load old blogs
    old_texts, old_titles = load_blogs("blogs.json")
    
    # Combine old + the one new blog
    all_texts = old_texts + [NEW_BLOG_TEXT]
    all_titles = old_titles + ["NEW BLOG → Check me!"]

    # Embed everything at once (fastest way)
    all_embeddings, model = embed(all_texts)

    # UMAP to 2D
    reducer = umap.UMAP(n_neighbors=5,
                        n_components=2,
                        min_dist=0.0,
                        metric='cosine',
                        random_state=42)
    umap_2d = reducer.fit_transform(all_embeddings)

    # Split back
    old_points   = umap_2d[:-1]      # first 12
    new_point    = umap_2d[-1]       # the last one

    # ================= PLOT =================
    plt.figure(figsize=(13, 10))
    
    # Old blogs — blue
    plt.scatter(old_points[:, 0], old_points[:, 1],
                c='dodgerblue', s=180, edgecolors='black', alpha=0.85, label="Your 12 existing blogs")
    
    # Number them
    for i, title in enumerate(old_titles):
        plt.annotate(f"{i+1}", (old_points[i,0], old_points[i,1]),
                     fontsize=11, fontweight='bold', ha='center', va='center')

    # NEW BLOG — bright red star + arrow
    plt.scatter(new_point[0], new_point[1],
                c='red', s=500, marker='*', edgecolors='darkred', linewidth=2,
                label="YOUR NEW BLOG", zorder=10)
    
    plt.annotate("NEW BLOG → Is it far enough?",
                 xy=(new_point[0], new_point[1]),
                 xytext=(new_point[0] + 0.5, new_point[1] + 0.8),
                 arrowprops=dict(arrowstyle='->', color='red', lw=3),
                 fontsize=14, fontweight='bold', color='red',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="pink", alpha=0.7))

    plt.title("BAAI/bge-small-en-v1.5",
              fontsize=16, pad=20)
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Bonus: print exact max cosine to any old blog
    from sklearn.metrics.pairwise import cosine_similarity
    cosines_to_old = cosine_similarity(all_embeddings[-1:].reshape(1, -1), all_embeddings[:-1])[0]
    max_cosine = cosines_to_old.max()
    
    print(f"\nMax cosine similarity to any existing blog: {max_cosine:.3f}")
    if max_cosine <= 0.68:
        print("GREEN → Unique enough → PUBLISH!")
    elif max_cosine <= 0.73:
        print("YELLOW → Borderline → minor rewrite recommended")
    else:
        print("RED → Too similar → regenerate with stronger diversification")