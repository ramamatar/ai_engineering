import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
dotenv.load_dotenv()
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

class Agent:
    def __init__(self):
        self.client = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.1,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
        
    def chat(self):
        history= [HumanMessage('i am sorry'),AIMessage("ozur dilerim"), HumanMessage("Good morning"),AIMessage("gunaydin")]
        prompt= ChatPromptTemplate.from_messages([
           ("system", "you are a translator from {origin} to {to}"), MessagesPlaceholder(variable_name="conversation_history"), ('human', '{input}')
       ])
        chain = prompt | self.client
        response= chain.invoke({'origin': 'English', "to" : 'Turkish',"conversation_history": history, 'input' : 'i miss u so much'})
        print(response.content)

def main():
    agent = Agent()
    agent.chat()

if __name__ == "__main__":
    main()