from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens = 500
)

prompt = PromptTemplate(
    template = "Summarize this text {text}"
)
parser = StrOutputParser()
chain = prompt | model | parser

loader = TextLoader("cricket.txt", encoding = "utf-8")
docs = loader.load()

result = chain.invoke({"text":docs[0].page_content})
print(result)
# print(docs[0].page_content)