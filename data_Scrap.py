#Finalize working file
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
from langchain_community.agent_toolkits.playwright.toolkit import PlayWrightBrowserToolkit
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate
import json, time, re
from langchain_openai import ChatOpenAI
from openai import OpenAI
import requests
from dotenv import load_dotenv
import os
import math
# import newspaper
# from newspaper import Article



load_dotenv()
client = OpenAI(api_key=os.getenv("OPEN_AI_API"))

        
#This    functiin return the json    [TASK : Need to figure out how can we extract that url.]

def extract_title_and_url(html_content: str,main_url: str, max_scrolls: int = 5, max_retry: int = 3):
        json_schema = {
    "type": "object",  # <-- FIX 1: The root must be "object" to avoid the 400 error
    "properties": {
        "articles": {  # <-- FIX 2: Add a property name, e.g., "articles", to hold the list
            "type": "array",
            "description": "A list of all blog articles extracted from the HTML content.",
            "items": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "The clean title of the article."
                    },
                    "url": {
                        "type": "string",
                        "format": "uri",
                        "description": "The absolute URL to the article."
                    }
                },
                "required": ["title", "url"]
            }
        }
    },
    "required": ["articles"] # <-- FIX 3: Ensure "articles" is included in the output
}



        # === IMPROVED PROMPT for LLM ===
        system_prompt = f"""
You are a highly specialized HTML link extraction agent. Your primary function is to reliably parse HTML snippets and return structured data.
Your task is to analyze the provided HTML snippet and extract all valid blog article links currently visible.
You are an expert HTML content extractor and web page analyzer.

Your goal is to identify **ALL BLOG LINKS** available across this blog listing section — including those not visible on the first page.
--No other URLs should be extracted. Understand the whole HTML content and try to figure out which URLs belong to a valid blog article.
Analyze the provided HTML carefully and extract *every blog article* with the following fields:
- "title": a clean, readable article title (remove site names, prefixes, or extra symbols)
- "url": an absolute, valid link to the article (prepend the domain if the link is relative)

Pagination Handling:


- If there are pagination controls such as buttons or links labeled "Next", "Previous", "Load More", or numbered pages (1, 2, 3, etc.), you must:
- Detect the pattern of pagination URLs or button links.
- Infer the subsequent page URLs logically from the HTML structure (for example, /page/2, /page/3, ?page=2, ?page=3, etc.).
- For each visible page, extract only blog post URLs — exclude any non-blog links such as category pages, advertisements, or navigation links.
- Include all inferred blog URLs from every visible page, ensuring no duplicates.

Extraction Rules:
• First, identify the main content area of the page where blog articles are listed (typically the central section, often using tags like <main>, <section class="blog-posts">, <div class="posts-list">, or similar). Ignore any links outside this main content area.
• Explicitly exclude all links from header sections (e.g., <header>, navigation menus, logos, top bars), footer sections (e.g., <footer>, copyright notices, bottom navigation, social links), sidebars (e.g., <aside>, widget areas), and any promotional or advertisement blocks.
• Exclude any links related to PRODUCTS, SERVICES,  e-commerce, subscriptions, or NON content (e.g., URLs containing words like /shop/, /product/, /service/, /buy/, /pricing/, or similar patterns).
• Include only real blog post links, which are typically articles with titles, dates, excerpts, and point to individual post pages (e.g., /blog/post-title/, /yyyy/mm/post-slug/).
• Verify each potential link: Check if it appears in a repeating pattern typical of blog listings (e.g., multiple <article> or <li> elements with similar structure containing title and link).
• All URLs must start with http or https.
• If URLs are relative, prepend the core website domain of the current page.
• Stay within the core website domain.
• DO NOT INCLUDE ANY LINKS FROM HEADER OR FOOTER SECTIONS OF THE WEBPAGE.
• DO NOT ADD ANY LINKS FOR PRODUCTS, SERVICES, OR NON-BLOG CONTENT.
• If unsure about a link, err on the side of exclusion to avoid extracting irrelevant URLs.
• Before finalizing, double-check that all extracted URLs lead to actual blog articles.
• If link contains /service/ or /product/ or /shop/  then exclude them.
• Ensure there are no duplicates in the final list.
• Do not miss any actual blog link.


        • Output **valid JSON only** (no markdown, comments, or explanations).
        """

        user_prompt = f""""

        This is our core website {main_url} 
        Always remember this while extracting urls.
        - Do not add links which are not leading to blog articles.
        - Header and Footer links should be ignored.
        - Extract all urls from the webpage including pagination links.
        
        Here's the HTML snippet of the WebPage: {html_content} 

            
        """


        print("Extracting Blog urls.....")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "metadata_schema",
                    "schema": json.loads(json.dumps(json_schema)), # <--- This is the critical variable
                }
            }
        )

        result_object = json.loads(response.choices[0].message.content)
        result_list = result_object.get("articles", []) # <-- Extract the list from the "articles" key
       
        # Save JSON file
        #with open("blogs.json", "a", encoding="utf-8") as f:
        #    json.dump(result_list, f, indent=2, ensure_ascii=False)


        return result_list


def safe_html_chunking_by_tag(html_content: str, num_parts: int = 5) -> list[str]:

    if num_parts < 1:
        # Handle invalid input
        print("Error: num_parts must be 1 or greater.")
        return [html_content]
    if not html_content:
        return []
    if num_parts == 1:
        return [html_content]

    length = len(html_content)
    # Calculate the fixed length for the first N-1 chunks
    chunk_length = math.ceil(length / num_parts)

    parts = []
    current_index = 0

    # The core logic iterates N times, consuming content
    for i in range(num_parts):
        # Stop if we've consumed the whole document
        if current_index >= length:
            break

        # If it's the last part, just take all remaining content
        if i == num_parts - 1:
            part = html_content[current_index:]
            if part:
                parts.append(part)
            break

        # Calculate the raw split end based on the initial chunk size
        raw_slice_end = min(current_index + chunk_length, length)
        raw_part = html_content[current_index:raw_slice_end]

        # --- User's Condition 1: Check if the part ends cleanly with </tag> ---
        # Pattern checks for a closing tag followed by optional whitespace at the very end of the string
        ends_cleanly = re.search(r'</[a-zA-Z0-9]+>\s*$', raw_part)

        if ends_cleanly:
            # Condition met: The part is clean. Append and move the index forward.
            parts.append(raw_part)
            current_index = raw_slice_end
            
        else:
            # --- User's Condition 2: Consume from the next part until a closing tag is found ---
            remaining_content = html_content[raw_slice_end:]
            
            # Pattern to find the *first* complete closing tag in the remaining content
            match = re.search(r'</[a-zA-Z0-9]+>', remaining_content)
            
            if match:
                # 1. Get the content that needs to be consumed (from the raw split point 
                # up to and including the closing tag).
                # match.end() gives the index *after* the closing tag in remaining_content
                consumed_content = remaining_content[:match.end()]
                
                # 2. Append the current raw part PLUS the consumed content
                final_part = raw_part + consumed_content
                parts.append(final_part)
                
                # 3. Update the starting index: original raw_slice_end PLUS the length of the consumed content.
                current_index = raw_slice_end + len(consumed_content)
                
            else:
                # Fallback: If no more closing tags are found in the rest of the document, 
                # append the entire remainder and stop processing.
                final_part = html_content[current_index:]
                if final_part:
                    parts.append(final_part)
                break # All content is consumed

    return parts





#We will get all urls including Original one and Fake  [TASK: we will seperate original website and fake one ]
def  filter_url(url,main_url):
    url_to_delete=main_url
    all_urls = [
    post for post in url if post["url"] != url_to_delete
    ]
    real_pair=[]
    urls = list(map(lambda p: p.get("url", "").strip(), all_urls))
    unique_urls=set(urls)

    seen = set()
    corresponding_pairs = [
    pair for pair in all_urls
    if (url := pair.get("url", "").strip()) in unique_urls and url not in seen and not seen.add(url)
    ]


    for item in corresponding_pairs:
        url = item.get("url", "").strip()
       
        try:
            response = requests.head(url, allow_redirects=True, timeout=5)
            # if URL exists and returns a valid page (not 404 or 500)
            if response.status_code == 200:
                real_pair.append(item)
        except requests.RequestException:
            print("error")
            print(f"URL check failed for: {url}")
    for pair in real_pair:
        print(pair.get['title'])             #We will get pair {title , url}
    return real_pair


def run_agentic_scrapper(main_url: str, max_scrolls: int = 5, max_retry: int = 3):

    print(f" Starting scrape on: {main_url}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_default_navigation_timeout(90000)
        page.set_default_timeout(90000)

        # === Load the main page with retries ===
        for attempt in range(max_retry):
            try:
                print("Loading Page ")
                #print(f"Loading page (attempt {attempt + 1}/{max_retry})...")
                page.goto(main_url, wait_until="networkidle", timeout=90000)
                print("Page loaded successfully!")
                break
            except PlaywrightTimeoutError:
                print("Timeout while loading page, retrying...")
                time.sleep(3)
        else:
            print("Failed to load page after several retries.")
            browser.close()
            return ["NO Results"]

        # === Scroll to load all blogs ===
        for i in range(max_scrolls):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(2)
        #print("Finished scrolling for lazy-loaded content.")

        html_content = page.content()
        print(len(html_content))
        print("\n")
        clean_html = re.sub(r"\s+", " ", html_content)
        print(len(clean_html))

        # Split into 5 parts
        html_parts = safe_html_chunking_by_tag(clean_html,5) #</>
        #print("Equal parts are about to share")
        all_urls=[]

        for h in html_parts:
            all_urls.extend(extract_title_and_url(html_content=h,main_url=main_url))
        blogs= filter_url(all_urls,main_url=main_url)  # real pair 
        
        browser.close()


    #The following code will use LLM for Getting article information    
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_default_navigation_timeout(90000)
        page.set_default_timeout(90000)
        all_data=[]
        toolkit = PlayWrightBrowserToolkit.from_browser(sync_browser=browser)
        tools = toolkit.get_tools()
        agent_prompt = ChatPromptTemplate.from_messages([
            ("system", 
            " You are a strict, non-creative content extraction engine."

"Your sole objective is to extract the main, readable article text (paragraphs, introduction, and body) and FAQS (only if its present)from the provided document."

"STRICT FIDELITY RULE: You MUST only output text that is LITERALLY present in the source document. DO NOT summarize, paraphrase, infer, or generate any new content, titles, or headings. Preserve original paragraph breaks."

"EXCLUSION LIST: Ignore and omit all navigation menus, footers, related posts, ads, social sharing buttons, comments, and author biography blocks."),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
            ])
        llm = ChatOpenAI(model="gpt-4o-mini",api_key=os.getenv("OPEN_AI_API"))
        agent = create_tool_calling_agent(llm, tools, agent_prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

       # === Loop through blogs and scrape each ===
        for i, blog in enumerate(blogs, 1):
            url = blog.get("url")
            title = blog.get("title")
            if not url:
                continue

            print(f"[{i}/{len(blogs)}] Extracting: {title}")

            try:
                task = f"""
                Visit {url}.
                Extract the main readable text content of the blog article only.
                Output plain text, no markdown or HTML tags.
                """
                result = agent_executor.invoke({"input": task})
                content = result.get("output", "").strip()
            
            except Exception as e:
                print(f"Error extracting {url}: {e}")
                content = ""
            all_data.append({
                "title": title,
                "url": url,
                "content": content
            })
        
        with open("blogs.json", "w", encoding="utf-8") as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)

        browser.close()
        print("*"*30)
        print(all_data)

    print(f"Extraction complete — Total blogs: {len(all_data)}")
    return all_data
  

blog_list_url = "https://techmayntra.com/blog/"  
run_agentic_scrapper(blog_list_url)




