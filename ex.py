import json
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

# Use your env variable properly
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Please set OPENAI_API_KEY in your .env file")

# Initialize the LLM (this replaces client.chat.completions.create)
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)

# Bind structured JSON response (LangChain's native way - works perfectly with gpt-4o-mini)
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

def evaluate_blog_seo(newblog: str, keywords: str, title: str):
    system_prompt = f"""
Role: Expert Content Analyzer and Thematic Extractor.

Objective: To critically analyze the provided blog text and extract its core thematic essence, unique insights, main arguments, and structural blueprint into a concise summary. This summary will serve as the *strategic guide* for a full content rewrite, ensuring the regenerated piece is thematically aligned but structurally and lexically unique.

Topic: {title}
Primary Target Keyword: {keywords}

Blog Content to Analyze:
{newblog}

Extraction Requirements:

1.  **Core Thesis (1 sentence):** Identify the single, overarching argument or main takeaway of the entire article.
2.  **Unique Angles/Insights (2-3 bullet points):** List the most novel, counter-intuitive, or unique points of view presented that go beyond basic surface-level information.
3.  **Key Topic Sections/Structural Blueprint (3-5 bullet points):** List the primary headings or major topics covered in the article in logical order (e.g., Introduction, Problem/Challenge, Solution/Steps, Benefits, Conclusion).
4.  **Actionable Takeaways (1-2 sentences):** Summarize the main practical advice or steps a reader is expected to gain or implement after reading.

Format Requirement:
Provide **ONLY** the full, structured summary, labeling the sections clearly. Do not add any introductory or concluding remarks. This entire output will be stored as the variable 'summaries'.
"""

    # Call the structured LLM
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content="Evaluate the blog above and return the JSON result.")
    ])
    
    return response.content


blog='''
Title: \"Year-Round Themed Décor for Retail: Boost 2025-2026 Foot Traffic\"\n\nOne-line hook: Discover how year-round themed décor transforms retail spaces into customer magnets.\n\nFrom Christmas to Halloween, the power of themed décor for retail properties is undeniable. As we look forward to the best seasonal decorations for retail in 2025 and 2026, it’s clear that strategic decoration can enhance foot traffic every single day of the year. Businesses are increasingly tapping into this potential, transforming their spaces into dynamic environments that captivate and engage customers, making them memorable destinations.\n\n**Why Year-Round Themes Matter**\n\nThemed décor isn't just about celebrating holidays—it's a powerful tool for creating an immersive shopping experience. When retailers adopt a strategy that includes year-round themed décor, they attract and retain more customers. This approach goes beyond traditional holiday displays; it involves crafting unique atmospheres that resonate with consumers' emotions and interests all year long. For instance, spring floral arrangements or autumn harvest themes can evoke feelings of renewal and warmth, drawing people in during off-peak seasons.\n\n**Christmas Wonderland to Spooky Havens**\n\nAs we anticipate the best seasonal decorations for retail from 2025 to 2026, expect innovations that blend tradition with modern flair. During Christmas, think outside the box with interactive light displays and eco-friendly materials. These not only align with sustainability trends but also appeal to environmentally conscious shoppers. Meanwhile, as Halloween approaches, eerie yet inviting setups using projection mapping and fog machines can create unforgettable spooky havens. Such creativity ensures your store remains top-of-mind for both regulars and new visitors alike.\n\n**Spring Blossoms and Summer Vibes**\n\nSpring and summer offer ample opportunities for themed décor for retail properties to shine. Embrace vibrant pastels and fresh greenery to signify new beginnings. Consider incorporating elements like indoor gardens or virtual reality experiences showcasing exotic locations. As temperatures rise, beach themes or tropical motifs can transport customers to sunny paradises, encouraging longer stays and increased sales.\n\n**Leveraging Technology in Décor**\n\nIncorporating technology into themed décor will be pivotal in 2025 and 2026. Augmented Reality (AR) and Virtual Reality (VR) can transform static displays into interactive adventures. Imagine customers walking through a winter wonderland via VR goggles or using AR apps to see potential home decorations within your store. This tech-savvy approach not only enhances the shopping experience but also differentiates your brand in a competitive market.\n\n**Sustainability Trends in Décor**\n\nWith growing awareness around environmental issues, sustainable practices in themed décor are no longer optional—they're essential. Opt for reusable materials, energy-efficient lighting, and biodegradable products. By doing so, you not only reduce your carbon footprint but also appeal to the increasing demographic of eco-conscious consumers who prioritize sustainability in their purchasing decisions.\n\n**Case Study: Success Through Consistency**\n\nConsider a local bookstore that embraced year-round themed décor. By integrating literary-themed decorations throughout the year—from classic tales in winter to beach reads in summer—the store saw a steady increase in foot traffic. Customers began associating the space with a consistently engaging atmosphere, leading to higher sales and improved community presence.\n\n**Conclusion: Why Invest in Themed Décor?**\n\nInvesting in themed décor for retail properties is a smart strategy to boost foot traffic continuously. By planning ahead for the best seasonal decorations for retail in 2025 and 2026, businesses can create compelling, diverse environments that keep customers returning. Whether it's a charming Christmas setting or a playful summer escape, thoughtful design captivates audiences and encourages exploration and purchases.\n\nHarness the transformative power of themed décor today and watch your business thrive across seasons.'''


keywords='''themed décor for retail properties, best seasonal decorations for retail 2025 2026'''

title='''From Christmas to Halloween: How Year-Round Themed Décor Boosts Foot Traffic 365 Days a Year'''

res=evaluate_blog_seo(blog,keywords,title)

print(res)