

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from datetime import datetime
import random


documents = []


categories = ["tech", "business", "science", "health", "education"]
authors = ["Alice Johnson", "Bob Smith", "Carol Lee", "David Kim", "Emma Brown"]


sample_texts = [
    "Python 3.12 introduces new performance improvements and type checking features.",
    "AI models are becoming more efficient with quantization techniques.",
    "Quantum computing breakthrough reported by leading research lab.",
    "Remote work trends show increased productivity in tech companies.",
    "New study links sleep quality to cognitive performance.",
    "Blockchain adoption growing in supply chain management.",
    "Climate change report highlights urgent need for renewable energy.",
    "Machine learning bias detection tools gain popularity.",
    "Startup funding reached record levels in Q4 2024.",
    "Neural networks explained: from perceptrons to transformers.",
    "5G networks now deployed in over 100 countries worldwide.",
    "Data privacy regulations impact global tech companies.",
    "CRISPR gene editing advances medical research significantly.",
    "Online education platforms see massive enrollment growth.",
    "Cybersecurity threats evolve with ransomware-as-a-service.",
    "Electric vehicle sales surpass expectations in 2024.",
    "Natural language processing powers modern chatbots.",
    "Cloud computing dominates enterprise infrastructure.",
    "Robotics integration transforming manufacturing industry.",
    "Mental health awareness campaigns show positive results.",
    "Web3 technologies challenge traditional finance models.",
    "Augmented reality applications expand beyond gaming.",
    "Sustainable investing becomes mainstream strategy.",
    "Bioinformatics tools accelerate drug discovery.",
    "DevOps practices improve software delivery speed.",
    "Edge computing reduces latency in IoT applications.",
    "Diversity in tech workforce shows gradual improvement.",
    "Space exploration receives increased private funding.",
    "Personalized medicine tailored to genetic profiles.",
    "Open source software powers majority of internet.",
    "Metaverse concepts evolve into practical applications.",
    "Zero trust security model gains enterprise adoption.",
    "Autonomous vehicles complete successful pilot programs.",
    "Renewable energy storage solutions advance rapidly.",
    "Generative AI creates new creative possibilities."
]


start_date = datetime(2023, 1, 1)
end_date = datetime(2025, 12, 31)
date_range = (end_date - start_date).days

for i, text in enumerate(sample_texts):
    random_date = start_date + datetime.timedelta(days=random.randint(0, date_range))
    doc = Document(
        page_content=text,
        metadata={
            "category": random.choice(categories),
            "date": random_date.strftime("%Y-%m-%d"),
            "author": random.choice(authors),
            "priority": random.choice([1, 2, 3]),
            "doc_id": i
        }
    )
    documents.append(doc)

print(f"Created {len(documents)} documents with rich metadata\n")


embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="filtered_docs",
    persist_directory="./chroma_filtered_db" 
)

print("Vector database created with metadata!\n")



query = "latest technology updates"

print(f"Query: \"{query}\"\n")


print("Without filters:")
results = vectorstore.similarity_search(query, k=3)
for i, doc in enumerate(results, 1):
    meta = doc.metadata
    print(f"{i}. [{meta['category'].upper()}] {meta['date']} - {meta['author']}")
    print(f"   {doc.page_content[:100]}...\n")


print("With filter (category='tech'):")
results_tech = vectorstore.similarity_search(
    query,
    k=3,
    filter={"category": {"$eq": "tech"}}
)
for i, doc in enumerate(results_tech, 1):
    meta = doc.metadata
    print(f"{i}. [{meta['category'].upper()}] {meta['date']} - {meta['author']}")
    print(f"   {doc.page_content[:100]}...\n")


print("With filter (date >= '2024-01-01'):")
results_recent = vectorstore.similarity_search(
    query,
    k=3,
    filter={"date": {"$gte": "2024-01-01"}}
)
for i, doc in enumerate(results_recent, 1):
    meta = doc.metadata
    print(f"{i}. [{meta['category'].upper()}] {meta['date']} - {meta['author']}")
    print(f"   {doc.page_content[:100]}...\n")


print("With combined filter (category='tech' AND date>='2024-01-01'):")
results_tech_recent = vectorstore.similarity_search(
    query,
    k=3,
    filter={
        "$and": [
            {"category": {"$eq": "tech"}},
            {"date": {"$gte": "2024-01-01"}}
        ]
    }
)
for i, doc in enumerate(results_tech_recent, 1):
    meta = doc.metadata
    print(f"{i}. [{meta['category'].upper()}] {meta['date']} - {meta['author']}")
    print(f"   {doc.page_content[:100]}...\n")


print("With MMR search (diverse results):")
mmr_results = vectorstore.max_marginal_relevance_search(query, k=5, fetch_k=20)
for i, doc in enumerate(mmr_results[:3], 1):
    meta = doc.metadata
    print(f"{i}. [{meta['category'].upper()}] {meta['date']} - {meta['author']}")
    print(f"   {doc.page_content[:100]}...\n")