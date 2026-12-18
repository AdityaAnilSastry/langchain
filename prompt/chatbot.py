from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


#This lacks chat history, as each request is stateless, so use chat_history
chat_history = []
while True:
    user_input = input("You: ")
    chat_history.append(user_input)
    if user_input == "exit":
        break
    # result = model.invoke(user_input)
    result = model.invoke(chat_history)
    chat_history.append(result.text)
    print("AI: ", result.text)
print("Chat history: ", chat_history)

''' When the chat history is too long, since its a list the user and AI's messages are just appended
to the list, hence we have to use dictionaries to store the chat history, so that we can keep track of the messages and their order.'''