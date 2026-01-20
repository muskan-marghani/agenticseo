from pathlib import Path
import csv
import os
import json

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

import csv
from pathlib import Path

def write_log(
    Iteration,
    Current_Cosine_Score,
    Current_Density,
    Feedback_User_Prompt,
    Blog,
    Summaries_List,
    Cosin_similarity_list,
    Cosin_Val,
    Seo_Score,
    Seo_Val,
    Best_Cosine_Score,
    Best_Summary,
    log_file="log_data.csv"
) -> None:

    log_path = Path(log_file)
    file_exists = log_path.exists()

    try:
        with log_path.open(mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            # Write header only if file doesn't exist yet
            if not file_exists:
                writer.writerow([
                    "Iteration",
                    "Current_Cosine_Score",
                    "Current_Density",
                    "Feedback_User_Prompt",
                    "Blog",
                    "Summaries_List",
                    "Cosin_similarity_list",
                    "Cosin_Val",
                    "Seo_Score",
                    "Seo_Val",
                    "Best_Cosine_Score",
                    "Best_Summary"
                ])

            # Write the actual data row — nicely formatted
            writer.writerow([
                Iteration,
                round(Current_Cosine_Score, 4),
                round(Current_Density, 4),
                Feedback_User_Prompt,
                Blog,
                " | ".join(Summaries_List),
                " | ".join([f"{x:.4f}" for x in Cosin_similarity_list]),
                Cosin_Val,
                round(Seo_Score, 2),
                Seo_Val,
                round(Best_Cosine_Score, 4),
                Best_Summary
            ])

        print(f"data inserted")

    except Exception as e:
        print(f"Failed to write log: {e}")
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

def save_summary(Summaries_List):
    # Keep only last MAX_LOGS entries
    Summaries_List = Summaries_List[-3:]
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(Summaries_List, f, indent=2, ensure_ascii=False)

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
