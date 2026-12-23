from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
    max_output_tokens = 500
)

template1 = PromptTemplate(
    template = "Write a detailed report on {topic}"
)
template2 = PromptTemplate(
    template = "Summarize the following text: {text}"
)
prompt1 = template1.invoke({"topic":"Football"})
result1 = model.invoke(prompt1)

print(result1.usage_metadata['output_tokens'])

#AIMessage is accessed using .content
prompt2  = template2.invoke({"text":result1.content})
result2 = model.invoke(prompt2)

print(result2.usage_metadata['output_tokens'])

