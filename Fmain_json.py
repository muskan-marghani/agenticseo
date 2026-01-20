#need to change collection_name in create_and_save_db

from db_fun import clean_db,create_and_save_db,add_docs_and_metadata,find_similar_texts
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from Ftool import run_agentic_scrapper
from BM25 import get_bm_similarity
from SEO_judge import evaluate_blog_seo
from Get_Blog import GetBlog
import json
import os
#Data collection and file creation

#User Inputs
topic = "Impact of Custom Christmas Design on Brand Visibility"
keyword = "Customized decorations,Seasonal promotions" #Shopper engagement,Brand recognition,Corporate Christmas design" 
blog_list_url = ["https://www.dekra-lite.com/blogs/theworkshop"]




#Intialize LLM model
OPENAI_API_KEY = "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"
llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",
    temperature=0.7
)

print("Hello")


#Extracting data
blogs=[]
if len(blog_list_url)>1:
    for i in blog_list_url:  # or whatever range/loop you use
        result = run_agentic_scrapper(llm=llm,main_url=i)  # returns a list of dicts  title,url,content 
        blogs.extend(result)     # flatten all lists into one
        print("working")
else:
    b="".join(blog_list_url)
    blogs=run_agentic_scrapper(llm=llm,main_url=b)
print("Blogs are extracted")




#This part deals with embedding and vector db and retrival.
clean_db()
collection = create_and_save_db(db_path="chroma_db", collection_name="wisdomsquare_articles")
add_docs_and_metadata(collection,blogs)
print("Database ban gaya")

#Generate Blogs
Feedback_Prompt = f""" """
Generated_blog=GetBlog(topic,keyword,llm,Feedback_Prompt)


print(Generated_blog)






def check_blog(Generated_blog, collection, llm, keyword, topic):
    while True:
        print("\nRunning Blog Validation...")

 
        similar_results = find_similar_texts(collection, Generated_blog, top_n=3)
        gen_blog_sim = similar_results[0].get('similarity_percent', 0)
        print(f"Similarity with existing blogs: {gen_blog_sim:.2f}%")

        if gen_blog_sim >= 30:
            print(" Blog is too similar to existing content. Regenerating...")
            Feedback_Prompt = f"""

Goal: As an expert SEO content creator and editor, your task is to rewrite the provided blog post to create a unique, plagiarism-free, SEO-friendly, and factually consistent article that is ready for immediate publication.
Topic: {topic}
Primary Keywords: {keyword}
Original Blog Text :{Generated_blog}                                    
Current Similarity Score: {gen_blog_sim}


Instructions:

Rewrite the entire article using substantially different phrasing, sentence structure, and examples and even diffierent writing styles.
Maintain  fidelity to the original topic, meaning, and factual data. 
Do  invent new data or Do notintroduce irrelevant information.Optimize for SEO by naturally incorporating the primary keywords.
Crucially, aim for a final output with a similarity score of 30% or less compared to the original text. Consider the current similarity score and try to reduce the number.

Output Requirements: 

Provide only the final, unique blog text, ensuring it is:
Original and plagiarism-free.
Clear, engaging, and professional.
Well-structured with clear headings, subheadings, and a concluding section.

            """
            Generated_blog = GetBlog(topic, keyword, llm, Feedback_Prompt)

            print("We have failed at similarity score")
            continue  # recheck after regeneration

     
        SEO_Result = evaluate_blog_seo(llm, Generated_blog, keyword, topic)
        Final_Score = SEO_Result.get('total_score', 0)
        Final_Advice = SEO_Result.get('summary', '')

        print("----------------------------------------------------------------------------------------------------")
        print(f"SEO Final Score: {Final_Score}")
        print(f"SEO Advice: {Final_Advice}")
        print("----------------------------------------------------------------------------------------------------")

        if Final_Score < 60:
            print("SEO score too low. Regenerating...")
            Feedback_Prompt = f"""
            The following blog has a low SEO score ({Final_Score}/80).
            Please regenerate a more SEO-optimized and engaging version around the same topic and keyword.
            Blog: {Generated_blog}
            """
            Generated_blog = GetBlog(topic, keyword, llm, Feedback_Prompt)
            print("We have failed at SEO score")
            continue  # keep checking until it passes

    
        print("Blog passed all validation checks! Ready to publish.")
        return {
            'status': 'ready',
            'blog': Generated_blog,
            'seo_score': Final_Score,
            'similarity': gen_blog_sim,
            'advice': Final_Advice
        }
answer=check_blog(Generated_blog,collection,llm,keyword,topic)