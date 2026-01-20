from langchain.schema import HumanMessage, SystemMessage
from fastapi import FastAPI

from langchain_openai import ChatOpenAI

import os

from dotenv import load_dotenv


load_dotenv()

app = FastAPI(title="Blog Generator API")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "YOUR_API_KEY_HERE"


def summarize_Iteration(i: int,blog,llm,keywords) -> str:  
    
    system_prompt= f"""
You are an expert content analyst. Your only job is to dissect the given blog post and extract every hidden detail, 
especially internal topics, examples, and phrasing patterns.
 
Focus 100% on the INTERNAL elements — NOT the main topic.
Remeber secondary keywords are other then {keywords}.
and Topics which are not focused on {keywords} are subtopic/Internal topic

Output MUST be in this exact format (do not add anything else):
Internal topics means any subtopics or themes discussed within the blog that are not the main focus.
unqiue phrasing means any specific way of writing or angle used in the blog that stands out.
notrable examples means any specific examples, case studies, anecdotes, or references used in the blog to illustrate points.
topics that contributed for higher similarity scores means any topics, themes, or subjects within the blog that are more repited or emphasized, leading to higher similarity scores with other content. These are the topics to avoid in the next iteration to ensure diversity and originality.



====== START ======
Iteration {i} Blog summary
Internal Topics: abc, xyz, ...
Notable Examples Used: abc, xyz, ...
Unique Phrasing/Angles: abc, xyz, ...
Topics that contributed for heigher similaity scores: abc, xyz, ... (Must Avoid these in next iteration)
=======END=======

    """

    print(type(blog))
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=blog)
    ]

    try:
        response = llm.invoke(messages)
        ai_content = response.content.strip()

        return ai_content

    except Exception as e:
        print(f"Error generating blog: {e}")
        return None

lm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o",
            temperature=0.7,
            top_p=1,
            presence_penalty=2.0,
            frequency_penalty=2.0
            )
