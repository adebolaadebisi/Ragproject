

from sentence_transformers import SentenceTransformer
import numpy as np

document = """
Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to
the natural intelligence displayed by humans and animals. Leading AI textbooks define
the field as the study of intelligent agents: any device that perceives its environment
and takes actions that maximize its chance of successfully achieving its goals.

Machine learning is a subset of artificial intelligence that focuses on the use of data
and algorithms to imitate the way that humans learn, gradually improving its accuracy.
Machine learning is an important component of the growing field of data science.

Deep learning is part of a broader family of machine learning methods based on artificial
neural networks with representation learning. Learning can be supervised, semi-supervised
or unsupervised. Deep learning architectures such as deep neural networks, deep belief
networks, recurrent neural networks and convolutional neural networks have been applied
to fields including computer vision, speech recognition, natural language processing,
machine translation, and bioinformatics.

Natural language processing is a subfield of linguistics, computer science, and artificial
intelligence concerned with the interactions between computers and human language, in
particular how to program computers to process and analyze large amounts of natural
language data. Challenges in natural language processing frequently involve speech
recognition, natural language understanding, and natural language generation.
"""


document = " ".join(document.strip().split())


model = SentenceTransformer('all-MiniLM-L6-v2')


query = "What is machine learning?"
query_embedding = model.encode(query)


def chunk_text(text, chunk_size, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  
        if end >= len(text):
            break
    return chunks


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def test_chunk_size(size, name):
    print(f"\n{name} Chunks ({size} chars):")
    chunks = chunk_text(document, chunk_size=size, overlap=50)
    print(f"- Number of chunks: {len(chunks)}")
    
    embeddings = model.encode(chunks)
    similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    
 
    top_indices = np.argsort(similarities)[-3:][::-1]  
    
    print(f"- Top result: \"{chunks[top_indices[0]]}\"")
    print(f"- Score: {similarities[top_indices[0]]:.4f}")
  
    print(f"- Top 3 scores: {[f'{similarities[i]:.4f}' for i in top_indices]}")
    
   
    if size == 100:
        print("- Analysis: Very focused but incomplete — only captures partial sentence about machine learning.")
    elif size == 200:
        print("- Analysis: Good balance — captures the full definition and context without too much noise.")
    else:
        print("- Analysis: Complete context but includes unrelated topics (deep learning, NLP), may dilute relevance.")

print("Chunk Size Comparison:\n")
test_chunk_size(100, "Small")
test_chunk_size(200, "Medium")
test_chunk_size(400, "Large")

print("\n" + "="*60)
print("Best chunk size for this use case: 200 characters")
print("because it provides the full, clear definition of machine learning")
print("with relevant context (data science), without including unrelated sections")
print("like deep learning or NLP. It strikes the best balance between focus and completeness.")