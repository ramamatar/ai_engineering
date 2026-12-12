
from transformers import pipeline

class Analyzer:
    def __init__(self):
        self.classifier= pipeline("zero-shot-classification", 'typeform/distilbert-base-uncased-mnli')
        self.messages = [
            {'role': 'system', 'content': 'Classify the sentiment of the text as positive, negative, or neutral.'},
            {'role': 'user', 'content': 'I absolutely loved this movie'},
            {'role': 'assistant', 'content': 'sentiment: positive'},
            {'role': 'user', 'content': 'it was terrible'},
            {'role': 'assistant', 'content': 'sentiment: negative'},
            {'role': 'user', 'content': 'nothing special'},
            {'role': 'assistant', 'content': 'sentiment: neutral'},
        ]
    
    def sentiment_analysis(self, text):
        labels = ["positive", "negative", "neutral"]
        result = self.classifier(text, candidate_labels=labels)
        return result



def main():
    analyzer = Analyzer()
    while True:
        text = input("Enter text to analyze sentiment (or 'exit' to quit): ").lower().strip()
        if text.lower() == 'exit':
            print("Exiting sentiment analysis.")
            break

    sentiment = analyzer.sentiment_analysis(text)
    print(f"Sentiment: {sentiment['labels']} with score: {sentiment['scores']}")

if __name__ == "__main__":
    main()