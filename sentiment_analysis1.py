import dotenv
import os
from openai import OpenAI


class Analyzer:
    def __init__(self):
        dotenv.load_dotenv()
        self.client = OpenAI(base_url="https://api.groq.com/openai/v1",
                             api_key=os.getenv("GROQ_API_KEY"))
        
        self.messages = [{"role": "system", "content": "You are a sentiment analysis assistant.classify the sentiment of the text as positive, negative, or neutral."}]
    
    def analyze_sentiment(self, text):
        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[*self.messages, {"role": "user", "content": text}]
        )
        return response.choices[0].message.content



def main():
    analyzer = Analyzer()
    sentiment = analyzer.analyze_sentiment("the weather is nice today")
    print(f"Sentiment: {sentiment}")

if __name__ == "__main__":
    main()