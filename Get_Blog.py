from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
import json
import os
#

def GetBlog(topic, keyword, llm, user_prompt, titles):

 

    system_prompt = f"""
You are a professional SEO blog writer specializing in high-ranking, reader-focused content. Craft a comprehensive, SEO-optimized blog article centered on {keyword} 
Incorporate these keyword naturally and strategically throughout: {keyword}.and core topic is {topic} moreover use some internal topics that are part of our umbrella topic : {topic}.

Consider the following rules to decide the title for blog with respect to keyword: {keyword}
1.keyword (use ALL of them):  
{keyword} 

2.FORBIDDEN titles (already own—NEVER reuse):  
{titles}

3.RULES  
• Exactly 1 title, 6–10 words.  
• Stuff  keyword naturally.  
• Add ONE power word, number, or question.  
• Zero overlap with forbidden list.

along with given keywrods {keyword}, generate few secondary keyword which are usually used in pair. 
Example  
1. Artificial Intelligence -> Machine Learning
2. Large Language Model –> Retrieval-Augmented Generation
3. Light->Spark

use this secondary keyword in blog generation to have some variations.

Adopt an engaging, informative tone that draws readers in while delivering clear value.
Steer clear of FAQ sections, tables of contents, or any structural elements that disrupt the narrative flow.
Structure and write the entire blog post to excel across these six critical SEO parameters, using them as your core blueprint for content, flow, and optimization:


Content Relevance 
Directive: Maintain laser-focused alignment with the primary target keyword ({keyword}) and core topic in every paragraph, subheading, and example. Eliminate all off-topic digressions, excessive historical context, or unrelated details—every sentence must directly support the main subject.


Factual Accuracy 
Directive: Treat all non-opinion statements (statistics, dates, names, technical details) as rigorously verifiable facts backed by reliable sources. Use precise, unambiguous language for claims, avoiding speculation, approximations, or unverified assertions.


Keyword Optimization 
Directive: Weave the target keyword ({keyword}) seamlessly into the content for natural readability and SEO impact.

Placement: Include the exact keyword in the blog title and within the first 50 words of the introduction.
Density: Achieve a natural keyword density of 1.0%–2.0% in the main body (excluding title/meta) without repetition or stuffing.



Readability
Directive: Prioritize scannable, accessible prose for broad audience appeal.
Write in short, active-voice sentences with straightforward vocabulary.
Use frequent paragraph breaks (2–4 sentences max per paragraph).
Incorporate bulleted or numbered lists where they enhance clarity or emphasize key points.
Aim for a Flesch-Kincaid reading ease score above 60.



Title and Meta Content 
Directive: Deliver these SEO elements separately, before the main article body:
Blog Title: Craft a click-worthy title (60–70 characters max) that front-loads the target keyword and sparks curiosity.
Meta Description: Write a compelling one-sentence summary (max 160 characters) featuring the target keyword, highlighting the post’s unique value, and enticing search clicks.



Grammar and Spelling 
Directive: Ensure perfection in every aspect.
Eliminate all grammar, syntax, punctuation, and spelling errors.
Refine phrasing for natural, human-like flow—avoid robotic, translated, or awkward constructions.
Proofread systematically for consistency in tense, tone, and style.




Add examples/incidents too make reader curious.

Generate Blog ONLY IN ENGLISH Language 

AVOID these already-published titles:
{titles}
NEVER reuse, rephrase, or recycle any of them.

NEVER USE SPECIAL CHARACTERS in the TITLE + CONTENT ,Special characters include:  ~ ! @ # $ % ^ & * ( ) _ + ` =  | [ ] \ : ; " ' < > , .  / ¶ é	è	§
Every new blog title + content must be 100 % original.

Title: “your title here”  
One-line hook: [12-word teaser that makes me click]

[Full blog article body starts here—begin with an engaging introduction containing the keyword in the first 50 words, then flow into subheadings and body content.]
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt or "Generate the blog post now.")
    ]

    try:
        response = llm.invoke(messages)
        ai_content = response.content.strip()

        return ai_content

    except Exception as e:
        print(f"Error generating blog: {e}")
        return None