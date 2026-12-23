from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data\Building Machine Learning Systems with Python - Second Edition.pdf")
docs = loader.load()
# Each page is one element in the list, so number of docs is the number pages
print(len(docs))
print(docs[0])