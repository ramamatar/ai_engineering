import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_closest(query, sentences):
    query_embedding = model.encode(query, convert_to_tensor=True)
    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)
    similarities = util.cos_sim(query_embedding, sentence_embeddings)
    closest_index = similarities.argmax().item()
    return sentences[closest_index]

def main():
    sentences = [
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = "i am feeling happy"
    closest = find_closest(query, sentences)
    print(closest)

    query_embedding = model.encode(query, convert_to_tensor=True)
    sentence_embeddings = model.encode(sentences, convert_to_tensor=True)
    results = util.semantic_search(query_embedding, sentence_embeddings, top_k=2)
    print(results)
if __name__ == "__main__":
    main()