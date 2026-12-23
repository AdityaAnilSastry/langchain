from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens = 500
)

parser = JsonOutputParser()


#parser.get_format_instruction() - Tells the LLM to produce output in JSON format(as we are using the JsonOutputParser)
template = PromptTemplate(
    template = "Give me the name, age of a Celebrity  {instruction}",
    partial_variables = {"instruction" :parser.get_format_instructions()}
)

#OR
# template = PromptTemplate(
#     template = "Give me the name, age of a Celebrity in JSON format"
# )

# Model generates JSON-formatted text (string-type), parser converts this into a Python Dictionary(dict-type)
chain = template | model | parser
result = chain.invoke({})
print(result)