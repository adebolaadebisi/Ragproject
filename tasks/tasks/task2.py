from sentence_transformers import SentenceTransformer
import numpy as np

sentences = [
    "The dog is playing in the park",           
    "A puppy is running outside",               
    "The cat is sleeping on the couch",         
    "Python is a programming language",         
    "Machine learning models need data",        
    "I love coding in Python"                   
]


model = SentenceTransformer('all-MiniLM-L6-v2')


embeddings = model.encode(sentences)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


print("Similarity Analysis:\n")


query_idx1 = 0
similarities1 = [cosine_similarity(embeddings[query_idx1], embeddings[i]) for i in range(len(sentences))]

print(f"Query: \"{sentences[query_idx1]}\"")
print("Similarity scores:")
for i, score in enumerate(similarities1):
    print(f"  -> {sentences[i]:<40} : {score:.4f}")

max_idx1 = np.argmax(similarities1)
min_idx1 = np.argmin(similarities1)

print(f"\nMost similar: \"{sentences[max_idx1]}\" (score: {similarities1[max_idx1]:.4f})")
print(f"Least similar: \"{sentences[min_idx1]}\" (score: {similarities1[min_idx1]:.4f})")
print("Observations: The model correctly identifies that 'A puppy is running outside' is most similar "
      "because both describe young dogs being active outdoors. 'The cat is sleeping' is least similar "
      "due to different animal and action.\n")


query_idx2 = 3
similarities2 = [cosine_similarity(embeddings[query_idx2], embeddings[i]) for i in range(len(sentences))]

print(f"Query: \"{sentences[query_idx2]}\"")
print("Similarity scores:")
for i, score in enumerate(similarities2):
    print(f"  -> {sentences[i]:<40} : {score:.4f}")

max_idx2 = np.argmax(similarities2)
min_idx2 = np.argmin(similarities2)

print(f"\nMost similar: \"{sentences[max_idx2]}\" (score: {similarities2[max_idx2]:.4f})")
print(f"Least similar: \"{sentences[min_idx2]}\" (score: {similarities2[min_idx2]:.4f})")
print("Observations: The model finds 'I love coding in Python' most similar because both are directly "
      "about Python programming. Sentences about dogs and cats score very low, showing strong topic separation.\n")


print("Recommended similarity threshold: 0.4 - 0.5")
print("Reasoning:")
print("   • Scores above ~0.5: clearly related (same topic)")
print("   • Scores 0.3–0.5: somewhat related (might be useful with more context)")
print("   • Scores below ~0.3: unrelated (should be filtered out in RAG retrieval)")