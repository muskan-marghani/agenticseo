from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

import ast



def GetKeywords(topic: str, keywords: str, llm: ChatOpenAI):


    system_prompt = f"""
You are an expert SEO and content strategist.

Goal:
Analyze a set of **primary keywords** to generate a comprehensive list of **high-value secondary and long-tail keywords** for content enrichment.

Input:
Primary keywords: **{keywords}**
Main topic: **{topic}**

Output Requirements:
1. Derive at least 10–15 highly relevant secondary and long-tail keywords.
2. Ensure all derived keywords align with the semantic meaning and user intent of the primary keywords.
3. Expand the topic by exploring related concepts, use cases, and common user questions.
4. Do not repeat or rephrase the primary keywords.
5. **Do not include explanations, outlines, or any additional text.**

Output Format:
Return the result **only** as a valid Python list of strings.  
Example output:
["keyword 1", "keyword 2", "keyword 3", ...]

"""

    # LangChain models expect a list of message objects
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="Generate the output as specified above.")
    ]

    # Use .invoke() or .predict_messages(), depending on your LangChain version
    response = llm.invoke(messages)

    # Extract text content from the response
    if hasattr(response, "content"):
        t= response.content
    else:
        t= str(response)


    return ast.literal_eval(t)

  
