from langchain_community.document_loaders import WebBaseLoader

url = "https://books.toscrape.com/"
loader = WebBaseLoader(url)
docs = loader.load()
print(len(docs))
