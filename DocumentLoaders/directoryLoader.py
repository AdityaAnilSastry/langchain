from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path = "data",
    glob = "*.pdf",
    loader_cls = PyPDFLoader
)
docs = loader.load()
# Each page is one element in the list (list of document objects using load()), so number of docs is the number pages
print(len(docs))
print(docs[0])

# Here we are loading all the pdf's present in the data directory, so all the pdf's are 
# brought inside the RAM, hence that's why we use lazy_load() instead of load()