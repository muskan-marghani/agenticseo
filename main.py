from fastapi import FastAPI
from pydantic import BaseModel
from db_fun import create_and_save_db, find_similar_texts
from langchain_openai import ChatOpenAI
from SEO_judge import evaluate_blog_seo
from Get_Blog import GetBlog
import os
import json
from dotenv import load_dotenv
from Density import caluculate_kde
from Summary import summarize_Iteration
import csv
import csv
from pathlib import Path
from typing import Any, Sequence, List

load_dotenv()

app = FastAPI(title="Blog Generator API")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "YOUR_API_KEY_HERE"

#                  
# Pydantic Request Models
#                  

class BlogRequest(BaseModel):
    topic: str
    keyword: str
    collection_name: str = "wisdomsquare_articles"




#                  
# Helper functions's Variables
#                  
summary_file='summary_file.json'
MAX_LOGS = 3
blog_path='blogs.json'
Blogs_PCA_path='Blogs_PCA.npy'
pca_model_path='pca_model_2d.joblib'
log_file = "log_data.csv"
blog_li=[]
Cosin_similarity_list=[]
Current_Density_List=[]
iteration_data = []




#                  
# Root Endpoint
#                  
@app.get("/")
def root():
    return {"message": "API is running successfully!"}

def write_log(
    iteration_count,
    Current_Cosine_Score,
    Current_Density,
    Feedback_User_Prompt,
    llm_response,
    summaries_List,
    Cosin_similarity_list,
    cosin_val,
    seo_score,
    seo_val,
    Best_Cosine_Score,
    Best_Summary,
    log_file="log_data.csv"
) -> None:
 
    log_path = Path(log_file)
    file_exists = log_path.exists()

    try:
        with log_path.open(mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Write header if file is new
            if not file_exists:
                writer.writerow([
                    "iteration",
                    "similarity_percent",
                    "Current_Density",
                    "User_Prompt",
                    "Llm Response",
                    "Summary",
                    "cosin list",
                    "Cosin_validation",
                    "SEO_Score",
                    "SEO_Validation",
                    "Best_Cosine_Score",
                    "Best Summary"
                ])

            # Write data row
            writer.writerow([
                iteration_count,
                Current_Cosine_Score,
                Current_Density,
                Feedback_User_Prompt,
                llm_response,
                " | ".join(summaries_List),  # Join list into readable string
                str(Cosin_similarity_list),      # Convert list to string
                cosin_val,
                seo_score,
                seo_val,
                Best_Cosine_Score,
                Best_Summary
            ])

        print(f"Added record: {iteration_count}")

    except OSError as e:
        print(f"Failed to write to log file {log_path}: {e}")

def load_sumarry():
    if os.path.exists(summary_file):
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, Exception):
            print("Corrupted log file. Starting fresh.")
            return []
    return []

def save_summary(summaries_List):
    # Keep only last MAX_LOGS entries
    summaries_List = summaries_List[-MAX_LOGS:]
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summaries_List, f, indent=2, ensure_ascii=False)

def get_titles():
    with open('blogs.json', 'r', encoding='utf-8') as f:
        blogs = json.load(f)
        blog_list = [blog['title'] for blog in blogs if 'title' in blog]
    f.close()
    titles= " ,".join(blog_list)
    return titles

def del_file(file_name):
    if os.path.exists(file_name):
        os.remove(file_name)
        print(f"Deleted existing file: {file_name}")

def del_images(folder_name):
    if os.path.exists(folder_name):
        for filename in os.listdir(folder_name):
            file_path = os.path.join(folder_name, filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    print(f"Deleted image file: {file_path}")
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")
def check_blog(Generated_blog, collection, temp, keyword, topic,titles):  

   
    iteration_count = 0
    Best_Cosine_Score=0
    Best_Summary=""
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "YOUR_API_KEY_HERE"
    Previous_Cosine_Score=0
    summaries_List=[]
    
    

    while True:
        print("======================================================================")
        llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o",
            temperature=temp,
            top_p=1,
            presence_penalty=2.0,
            frequency_penalty=2.0
        )
   
        
        iteration_count += 1

        print(f"Iteration {iteration_count}: Running Blog Validation...")
        print("Temperature value   :",temp)
   
        # Calculate Similarity
        similar_results = find_similar_texts(collection, Generated_blog, top_n=3)
        Current_Cosine_Score= similar_results[0].get('similarity_Distance', 0)
       

        print(f"Similarity with existing blogs: {Current_Cosine_Score:.2f}")


        if len(Cosin_similarity_list)==3:
                del Cosin_similarity_list[0]    
        Cosin_similarity_list.append(Current_Cosine_Score)

        
        

        #Current_Density Counting Function
        blog_li.append(Generated_blog)
        Current_Density=caluculate_kde(blog_path,Blogs_PCA_path,pca_model_path,new_blog=Generated_blog,gen_blog_list=blog_li,bw=0.9,i=iteration_count)
        print("Current_Density found = ",Current_Density)


        if len(Current_Density_List)==3:
            del Current_Density_List[0]
        Current_Density_List.append(Current_Density)
                    #Summary Section
        summaries_List = load_sumarry()
        Current_Summary=summarize_Iteration(i=iteration_count,blog=Generated_blog,llm=llm,keywords=keyword)

        summaries_List.append(
                Current_Summary
            )

        save_summary(summaries_List)


        #COSIN VALIDATION BLOCK
        if Current_Cosine_Score>=0.15:




            if len(load_sumarry())==3:
                summaries_List = load_sumarry()[-3:]
            else:
                summaries_List=load_sumarry()

          





            
            
            # Writing logic for the best score and summary
            if Best_Cosine_Score==0 and Best_Summary=="":
                Best_Cosine_Score=Current_Cosine_Score
                Best_Summary=Current_Summary
            else:
                Expected_Best_Cosin_Score=min(Cosin_similarity_list)

                if Expected_Best_Cosin_Score<Best_Cosine_Score:
                    Best_Cosine_Score=Expected_Best_Cosin_Score
                    print("Len of similarity score",len(Cosin_similarity_list))
                    print("Len of summaries_List",len(summaries_List))
                    
                    inx=Cosin_similarity_list.index(Expected_Best_Cosin_Score)
                    print(inx)
                    Best_Summary=summaries_List[inx]
                else:
                    Best_Cosine_Score=Best_Cosine_Score
                    Best_Summary=Best_Summary
            
            
            Loss_Value=Current_Cosine_Score - Previous_Cosine_Score
             
            print("Current similarity   :",Current_Cosine_Score)
            print("Previsou_sim     :",Previous_Cosine_Score)
            print("Delta    :",Loss_Value)
          


            Feedback_User_Prompt=f'''
Role: Expert SEO Content Creator and Plagiarism Prevention Specialist

Objective: To generate a  completely unique, highly SEO-optimized, and plagiarism-free blog post by comprehensively rewriting the provided original text.

Topic:{topic}

Primary Target Keyword (Focus):{keyword}

Input Data: 

-Original Blog Text (Source):{generate_blog}  
-Cosine similarity Metrics (Last 3 Iteration):{Cosin_similarity_list}  
- summaries_List of Last 3 iteration, This are the summaries_List of failed iterations/attemps so avoid creating something similar to this :{summaries_List}   
-Similarity Target (Best Score):{Best_Cosine_Score}
-Guidance Summary (Thematically Unique Content):{Best_Summary}


Core Strategy & Constraint:    

1.   Content Transformation: Re-architect the entire piece through profound rephrasing — overhaul sentence construction, enrich vocabulary, and reshape expression from the ground up. Go far beyond mere synonym swapping to create something authentically fresh.

2.   Search Engine Enhancement: Seamlessly weave the primary {keyword} and closely related semantic terms throughout the article in an organic, reader-friendly way that maximizes discoverability and ranking potential.

3.   Originality Mandate: Ensure the final output registers a cosine similarity of strictly less than {Best_Cosine_Score} (or below 20% if {Best_Cosine_Score} exceeds that threshold) . Use the core thematic essence and direction outlined in {Best_Summary} as a guide to craft maximum differentiation and uniqueness.
Output Requirement: 

Provide  ONLY  the fully rewritten, unique blog post ready for publication.

Target Similarity Score:  < { Best_Cosine_Score}  or  < 20% 
'''

               

            write_log(iteration_count,Current_Cosine_Score,Current_Density,Feedback_User_Prompt,Generated_blog,summaries_List,Cosin_similarity_list,cosin_val=False,seo_score=0,seo_val=False,Best_Cosine_Score=Best_Cosine_Score,Best_Summary=Best_Summary)

            if Loss_Value>0:       # Positive
                temp=temp+(0.025*Loss_Value)
                if temp>1 or temp>2:
                    temp=1
            else:
                temp=temp-(Loss_Value/0.025)
                if temp>1 or temp>2:
                    temp=1


                    
            llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o",
            temperature=temp,
            top_p=1,
            presence_penalty=2.0,
            frequency_penalty=2.0
            )


            previous_blog=Generated_blog
            Generated_blog = GetBlog(topic, keyword, llm, Feedback_User_Prompt,titles=titles,iteration_count=iteration_count)
            Previous_Cosine_Score=Current_Cosine_Score
            print("======================================================================")

            
            continue  # recheck after regeneration

        print("Clear validation")
        llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o",
            temperature=0.3
       
        )
      
        # SEO Evaluation
        SEO_Result = evaluate_blog_seo(llm, Generated_blog, keyword, topic)
        print(SEO_Result)
        Final_Score = SEO_Result.get('total_score', 0)
        Final_Advice = SEO_Result.get('summary', '')

        print("                    ")
        print(f"SEO Final Score: {Final_Score}")
        print(f"SEO Advice: {Final_Advice}")
        print("                    ")

        if Final_Score < 60:
            print("SEO score too low. Regenerating...")
            Feedback_User_Prompt = f"""
                The following blog has a low SEO score ({Final_Score}/80).
                Please regenerate a more SEO-optimized and engaging version.

                Blog: {Generated_blog}
                """
            Generated_blog = GetBlog(topic, keyword, llm, Feedback_User_Prompt,titles=titles)
            if not summaries_List :
                summaries_List=[]
            
            write_log(iteration_count,Current_Cosine_Score,Current_Density,Feedback_User_Prompt,Generated_blog,summaries_List,Cosin_similarity_list,cosin_val=True,seo_score=Final_Score,seo_val=False,Best_Cosine_Score=Best_Cosine_Score,Best_Summary=Best_Summary)
            continue  # keep checking until it passes
        

        #Log Book statment,
        if not summaries_List :
                summaries_List=[]            
                
        Feedback_User_Prompt="No specific User prompt as generated blog has cleared every validation"
        
        write_log(iteration_count,Current_Cosine_Score,Current_Density,Feedback_User_Prompt,Generated_blog,summaries_List,Cosin_similarity_list,cosin_val=True,seo_score=Final_Score,seo_val=True,Best_Cosine_Score=Best_Cosine_Score,Best_Summary=Best_Summary)
        del_file(log_file)
        #del_file(summary_file)
        #del_images("Density_Images")   
    
            
        print("Blog passed all validation checks! Ready to publish.")
        return {
            'status': 'ready',
            'blog': Generated_blog,
            'seo_score': Final_Score,
            'similarity': Current_Cosine_Score,
            'advice': Final_Advice
        }

           
@app.post("/generate_blog/")
async def generate_blog(request: BlogRequest):
    try:
        topic = request.topic
        keyword = request.keyword
        collection_name = request.collection_name

        # Initialize LLM
        llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o",
            temperature=0.7,
            top_p=1,
            presence_penalty=2.0
        )
      

        #  Load existing Chroma collection (not just the name)
        db_path = "chroma_db"
        collection = create_and_save_db(db_path=db_path, collection_name=collection_name)

        # Generate Blog
        Feedback_User_Prompt = ""
        titles=get_titles()
        Generated_blog = GetBlog(topic, keyword, llm,user_prompt= Feedback_User_Prompt ,titles=titles,iteration_count=0)
        print("Blog generated")
       
        # Validation
        result = check_blog(Generated_blog, collection, temp=0.7,keyword=keyword,topic=topic,titles=titles)
        return result

    except Exception as e:
        return {"error": str(e)}