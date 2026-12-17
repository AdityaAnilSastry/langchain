from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")
#Embedding of a single sentence
vector = embedding.embed_query("Delhi is the capital of India")
#print(str(vector))
documents = [
    "Bengaluru is the Silicon Valley of India",
    "Hyderabad is the capital of Telangana",
    "Mumbai is the financial capital of India",
]
vectors = embedding.embed_documents(documents)
print("Embeddings of multiple sentences:")
print(str(vectors))
#Using this embedding model we get 384 dimension embedding/vector