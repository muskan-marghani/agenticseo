import sys
import newspaper
from newspaper import Article, ArticleException

url = "https://wisdomsquare.net/enroute-digital-frontier-a-guide-to-successful-transformation/"

article = Article(url)

print("Downloading content...")
article.download()


print("Parsing article structure.....")
article.parse()

print("Information is printing........")        
print(f"Title: {article.title}")

authors_list = ", ".join(article.authors) if article.authors else "Not found"
print(f"Authors: {authors_list}")

date = article.publish_date if article.publish_date else "Not found"
print(f"Publish Date: {date}")

with open('check.txt','w') as file:
    file.write(article.text)
    file.close()

        

