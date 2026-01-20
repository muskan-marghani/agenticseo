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
    X12d = pca.fit_transform(embeddings)
    print(f"2D points → {X12d.shape} | Variance: {pca.explained_variance_ratio_.sum():.2%}")
    return X12d, pca

# ------------------- 4. KDE GLOW -------------------
def kde_glow(X12d, bw=0.9):

    kde = gaussian_kde(X12d.T, bw_method=bw)
    return kde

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
        X12d_old, pca = reduce_2d(old_emb)

        #Store it 
        np.save(Blogs_PCA_path, X12d_old)
        print(" Saved 2D embeddings to Blogs_PCA.npy")
        
        joblib.dump(pca, pca_model_path)
        print("Saved PCA model to pca_model_2d.joblib")

    return X12d_old,pca



from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def caluculate_kde(blog_path,Blogs_PCA_path,pca_model_path,new_blog,bw):


    X12d_old, pca = get_pca(blog_path,Blogs_PCA_path,pca_model_path)

    
    kde = kde_glow(X12d_old, bw=bw)
   

    new_emb = embed([new_blog])
    new_12d = pca.transform(new_emb)
    
    
    density_at_new = kde(new_12d.T)[0]
  
    return density_at_new

blog_path='blogs.json'
Blogs_PCA_path='Blogs_PCA.npy'
pca_model_path='pca_model_2d.joblib'
Generated_blog='''
Ditch the Stress, Hello to Fest: Using AI for Your Christmas Party InvitationsThe holiday season is magic, but let's be honest, organizing a Christmas party can be a holiday headache! Between finalizing the menu, planning the entertainment, and actually getting your decorations up, who has the time to design and word the perfect invitation?This year, it's time to let Santa's newest helper—Artificial Intelligence—take over. AI invitation generators are the ultimate party prep hack, turning a time-consuming task into a few minutes of festive fun. Here's how you can use AI to craft and send stunning Christmas party invitations this year.🎨 Design an Invitation That DazzlesForget wrestling with complicated design software. AI tools are making graphic design accessible to everyone, no matter your skill level.1. Give the AI a Simple PromptStart by telling the AI exactly what you want. Think of it as briefing a highly efficient, very fast designer. Your prompt should include:The Event: "Elegant Christmas cocktail party."Key Design Elements: "A deep emerald green and gold color scheme with a subtle art deco font and a background image of falling snow."The Mood/Tone: "Sophisticated and festive."The AI will instantly generate several unique visual concepts for you! Tools like Canva, Adobe Express, and specialized AI invitation generators offer this text-to-image capability, allowing you to generate stunning, customized visuals you won't find in a standard template.2. Customize and PersonalizeOnce the AI gives you a great starting point, you can easily tweak it. Most platforms offer a simple drag-and-drop editor where you can:Change Colors: Swap a deep red for a bright candy-cane stripe.Adjust Fonts: Make the main text stand out with a classic holiday script.Add Your Own Photos: Upload a family picture or a funny photo from last year's party for a truly personal touch.✍️ Craft the Perfect Festive WordingWriting the right invitation text is crucial—it needs to be clear, engaging, and set the perfect party tone. AI language models (like ChatGPT or integrated AI writers in design tools) are excellent at this.1. Generate the CopyInstead of agonizing over the perfect opening line, simply ask the AI to write it for you. Your prompt can be:"Write a fun, casual Christmas party invitation for a potluck dinner. The date is December 16th at 7 PM at 123 Holly Lane. Include a request for guests to bring a dessert or appetizer and an RSVP date of December 10th."AI's Potential Response:"Get ready to sleigh! You're invited to our Casual Christmas Potluck! Join us for a festive evening of good company and great food on Saturday, December 16th, at 7:00 PM at 123 Holly Lane. Please bring a savory appetizer or a sweet dessert to share. Don't be a Grinch—kindly RSVP by December 10th so we know who's coming! See you under the mistletoe!"2. Tailor the ToneNeed a different vibe? Just change the prompt!Prompt ToneExample WordingFormal"You are cordially invited to a Black Tie Holiday Gala..."Witty/Funny"Ditch the eggnog drama and join us for an Ugly Sweater Showdown..."Office/Corporate"Please join us for our Annual Company Holiday Celebration to thank you for a successful year..."🚀 Beyond the Invite: Smart Sending and RSVPsThe utility of AI doesn't stop at creation. Modern digital invitation platforms often integrate smart tools to manage the entire process:Smart RSVP Tracking: Digital invites can link to a landing page where guests can RSVP with a single click. The platform automatically tracks who has replied, sends reminders to those who haven't, and updates your headcount in real-time.Personalized Delivery: For a special touch, some AI tools can generate unique messages for each guest based on your guest list (e.g., "Looking forward to seeing you, Sarah!").Post-Party Follow-Up: Use the same AI tool to generate a quick, personalized "Thank You for Coming" message to send out after the event.🎁 Unwrap Your TimeUsing AI for your Christmas party invitations isn't about removing the personal touch; it's about saving your most precious holiday commodity: time.By automating the tricky parts of design and wording, you can focus on the fun stuff—like making sure your party is the highlight of the season. Let the AI do the heavy lifting so you can enjoy the holiday cheer!
'''
print(caluculate_kde(blog_path,Blogs_PCA_path,pca_model_path,new_blog=Generated_blog ,bw=0.9))