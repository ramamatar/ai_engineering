import os
import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
dotenv.load_dotenv()
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
def get_weather(city: str) -> dict:
  
   ''' get the weather for a given city Arg:m city: str: The name of the city to get the weather for. Returns: dict: A dictionary containing the weather information for the given city. '''
       
   return {
       "city": city, "weather": "sunny", "temperature": 25}

search_tool = TavilySearch(max_results=1, api_key=os.getenv("TAVILY_API_KEY"))

class Agent:
    def __init__(self):
        self.client = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
        self.messages = [SystemMessage("You are a helpful assistant. your name is ramram,give short answers, use provided tools when needed")]
        
        self.agent = create_agent(
            model=self.client,
            tools=[get_weather, search_tool]
        )
    
    def chat(self):
            while True:
                user_input = input("Ask something:(type q to quit) ").strip().lower()
                if user_input == "q":
                   break
                self.messages.append(HumanMessage(user_input))
                response = self.agent.invoke({'messages': self.messages})
                self.messages.append(response["messages"][-1])
                print(response["messages"][-1].content)
def main():
    agent = Agent()
    agent.chat()

if __name__ == "__main__":
    main()  