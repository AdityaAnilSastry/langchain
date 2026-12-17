from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Bengaluru is the Silicon Valley of India",
    "Hyderabad is the capital of Telangana",
    "Mumbai is the financial capital of India",
    "Jammu and Kashmir is the northernmost union territory of India",
]

query = "What is the Silicon Valley of India?"

doc_vector = embedding.embed_documents(documents)
query_vector = embedding.embed_query(query)

#Cosine Similarity requires both to be 2D arrays
#print(cosine_similarity([query_vector], doc_vector))

#To just get the 0th element i.e now we have 1D array

#print(cosine_similarity([query_vector], doc_vector)[0])

arr = cosine_similarity([query_vector], doc_vector)[0]

#np.argmax() gives the index of the maximum value in the array
max_i = np.argmax(arr)

print(query)
print(documents[max_i])
print("Similarity of:", arr[max_i])