# Using Chaining and StrOutputParser to parse the output of a model into a string.
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
model  = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_output_tokens = 500)

template1 = PromptTemplate(
    template = "Write a detailed report on {topic}"
)
template2 = PromptTemplate(
    template = "Summarize the following text: {text}"
)

parser = StrOutputParser()
chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({"topic":"Football"})
print(result)
