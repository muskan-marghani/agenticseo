

from langchain_core.messages import SystemMessage, HumanMessage


# Bind structured JSON response (LangChain's native way - works perfectly with gpt-4o-mini)

def evaluate_blog_seo(llm,newblog: str, keywords: str, title: str):
    json_llm = llm.with_structured_output(
    schema={
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "parameter": {"type": "string"},
                        "score": {"type": "integer"},
                        "advice": {"type": "string"}
                    },
                    "required": ["parameter", "score", "advice"],
                    "additionalProperties": False
                }
            },
            "total_score": {"type": "integer"},
            "summary": {"type": "string"}
        },
        "required": ["scores", "total_score", "summary"],
        "additionalProperties": False
    },
    method="json_mode"  # This forces valid JSON output
)

    system_prompt = f"""You are an expert SEO and content evaluator.

Keywords: {keywords}
Blog Title/Topic: {title}

Blog content to evaluate:
\"\"\"{newblog}\"\"\"

Score the blog on these exact 6 parameters (out of 80 total):

1. Primary Keyword Coverage (max 20)
Explanation: The content must thoroughly and comprehensively address the main topic/primary keyword. It should cover all fundamental aspects, user intents, and the 'pillar' concepts necessary to fully satisfy a reader's core information need. Insufficient depth or the omission of crucial sub-sections is a major deduction.

2. Secondary Keyword & Semantic Richness (max 15)
Explanation: The content must naturally integrate related concepts, topics, and long-tail keywords (secondary keywords) that support the primary keyword. This includes relevant synonyms, related questions, and contextual entities. The diversity of internal topic discussion must demonstrate a complete understanding of the subject ecosystem.

3. Factual Evidence (Statistics, Data, Citations) (max 15)
Explanation: All claims, figures, and non-opinion statements must be supported by verifiable, credible **statistics, data points, or expert citations**. The content must avoid vague qualifiers (e.g., "many people say," "a recent study") and instead use precise, recent, and attributed evidence to build trust and authority.

4. Illustrative Examples and Case Studies (max 10)
Explanation: The content must use clear, relevant, and engaging **real-world examples, analogies, or hypothetical case studies** to illustrate complex or abstract concepts. Examples should be distributed throughout the text to break down theory and make the information actionable and relatable for the reader.

5. Content Gaps and Completeness (max 10)
Explanation: This score measures the absence of significant, expected subtopics. The content must not leave any common or logical sub-questions unanswered. Any missing sections or important angles that a competitor covering the same topic would likely include will result in a deduction.

6. Topic Authority and Accuracy (max 10)
Explanation: The entire piece must present a high level of **Expertise, Authoritativeness, and Trustworthiness (E-A-T)** regarding the topic. It must not contain any outdated facts, logical inconsistencies, or common misconceptions about the subject matter. The treatment of the topic must be demonstrably accurate and professional.

CRITICAL: You MUST return valid JSON only that exactly matches the schema. No markdown, no extra text.
sample output:

{{
  "scores": [
    {{"parameter": "Content Relevance", "score": 18, "advice": "string"}},
    {{"parameter": "Factual Accuracy", "score": 14, "advice": "string"}},
    ...
  ],
  "total_score": 73,
  "summary": "One-paragraph overall assessment"
}}

Now evaluate the blog above and return the JSON.
"""

    # Call the structured LLM
    response = json_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content="Evaluate the blog above and return the JSON result.")
    ])
    #Seo_Analysis=dict()
    
    #Seo_Analysis['Total_Score']=response.get('total_score')
    #Seo_Analysis['Overall_Performance']=response.get('summary')
    
    #return Seo_Analysis
    return response

