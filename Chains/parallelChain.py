from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt1 = PromptTemplate(
    template = "Generate 5 Key notes on {text}"
)

prompt2 = PromptTemplate(
    template = "Generate 5 questions on {text}"
)

prompt3 = PromptTemplate(
    template = "Merge the notes {notes} and questions {quiz}"
)

text = [
    "Football, known as soccer in some countries, is the world's most popular team sport, uniting billions of fans and over 250 million players across more than 200 nations through its simple yet thrilling design. Played over 90 minutes between two teams of 11 players on a rectangular field, the game challenges outfield athletes to pass, dribble, and shoot a spherical ball into the opponent's net using only their feet, head, and torso, while only the goalkeeper may use their hands within the penalty area. Tracing its ancient roots to kicking games like China's cuju before being formally codified in England in 1863 and later governed internationally by FIFA, football demands exceptional stamina, teamwork, and tactical discipline. From neighborhood street matches and India’s historic footballing legacy—championed by icons like Sunil Chhetri—to massive global spectacles like the FIFA World Cup and UEFA Champions League, the sport endures because minimal equipment is needed to play and a single dramatic moment can unite communities worldwide."
]

parser = StrOutputParser()
model  = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_output_tokens = 500)

parallel_chain = RunnableParallel(
    {
        'notes':prompt1 | model | parser,
        'quiz':prompt2 | model | parser
    }
)

merge_chain = prompt3 | model | parser
chain = parallel_chain | merge_chain

result = chain.invoke({"text":text})
print(result)


