import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer
import time


dotenv.load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
class ChatBot:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_api_key
        )
        self.messages = [{"role": "system", "content": "You are a helpful assistant. your name is ramram, "
        "introduce yourself in the first response. give short answers, answer in a friendly manner."}]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0
    
    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return
        system_messages = [ m for m in self.messages if m["role"] == "system"]
        other_messages = [ m for m in self.messages if m["role"] != "system"]
        trimmed_messages =other_messages[-max_number:]

        self.messages = [*system_messages , *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 !=0:
            return
        system_messages = [ m for m in self.messages if m["role"] == "system"]
        other_messages = [ m for m in self.messages if m["role"] != "system"]
        early_messages, recent_messages = (other_messages[:-5], other_messages[-5:] )

        response = self.client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "system", "content": f"Summarize the following conversation in a few sentences, and keep the context of the conversation. Conversation: {early_messages}"}],
                    )

        summarized_messages = {"role": "system", "content": f"this is the summary of five early messages:{response.choices[0].message.content}"}
        self.messages = [*system_messages, summarized_messages, *recent_messages]
        print("Summarized early messages to keep the context of the conversation.")

    def bot(self, message):    
        self.messages.append({"role": "user", "content": message})
        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True
            )
        response_text= ''
        for chunk in response:
            if chunk.choices:
                delta= chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta 
                    

                if chunk.usage:
                    self.total_tokens += chunk.usage.total_tokens
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens
        
        self.messages.append({"role": "assistant", "content": response_text})    
        print("\n")
        self.summarize_messages()
        return response_text

    def chat(self):
        while True:
            self.iteration +=1
            encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
            user_input = input("Ask something:(type q to quit) ").strip().lower()
            if user_input == "q":
               break

            
            token_count = len(encoding.encode(user_input))
            
            if token_count > 10:
                print(f"Your input has {token_count} tokens, which exceeds the limit of 10 tokens. Please enter a shorter message.")
                continue
            if self.total_tokens > 10000:
                print(f"Total tokens used: {self.total_tokens}. You have exceeded the limit of 100 tokens. Please start a new session.")
                break
            self.bot(user_input)
            

    
    def report(self):
        for message in self.messages:
            print(message)

        print(f"Total tokens used: {self.total_tokens}")

        print(f'${(self.input_tokens *  0.05 + self.output_tokens * 0.08)/1_000_000:.2f}')
    
def main():
    chatbot = ChatBot()
    chatbot.chat()
    chatbot.report()







if __name__ =="__main__":
    main()

