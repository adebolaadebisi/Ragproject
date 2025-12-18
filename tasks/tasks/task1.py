
faq_text = """
Q: What is the return policy?
A: Items can be returned within 30 days of purchase with original receipt.

Q: Do you offer international shipping?
A: Yes, we ship to over 50 countries worldwide. Shipping times vary by location.

Q: How do I track my order?
A: Use the tracking number sent to your email after shipment.
"""

strategy_A = "custom separator-based: split by each new 'Q:'"
reason_A = """
FAQs have a very clear natural structure: each question starts with 'Q:' and is followed by its answer.
Splitting at every new 'Q:' keeps each question-answer pair complete and self-contained.
This is perfect for RAG because when someone asks about returns, we retrieve the full Q&A unit.
Character or sentence splitting would separate questions from answers → bad retrieval.
"""


lines = faq_text.strip().split('\n')
chunks_A = []
current_chunk = []

for line in lines:
    line = line.strip()
    if line.startswith("Q:"):
      
        if current_chunk:
            chunks_A.append("\n".join(current_chunk).strip())
            current_chunk = []
    if line: 
        current_chunk.append(line)


if current_chunk:
    chunks_A.append("\n".join(current_chunk).strip())

print("Document A chunks:")
for i, chunk in enumerate(chunks_A, 1):
    print(f"\n--- Chunk {i} ---\n{chunk}")



tech_text = """
Installation Guide

Step 1: Download the installer from our website.
Extract the zip file to your desired location.

Step 2: Run setup.exe as administrator.
Follow the on-screen instructions.

Step 3: Configure your API key in the settings file.
The settings file is located at config/settings.json.
"""

strategy_B = "custom: split by blank lines (paragraph/step boundaries)"
reason_B = """
Technical docs are organized into logical steps separated by blank lines.
Each step or section is a meaningful unit that should stay together.
Splitting on double newlines (\n\n) respects the document's natural structure.
This keeps instructions complete — no half-cut steps.
"""


chunks_B = [chunk.strip() for chunk in tech_text.strip().split('\n\n') if chunk.strip()]

print("\n\nDocument B chunks:")
for i, chunk in enumerate(chunks_B, 1):
    print(f"\n--- Chunk {i} ---\n{chunk}")



article_text = """
The Future of Renewable Energy

Solar and wind power have seen tremendous growth in recent years. As technology improves
and costs decrease, renewable energy becomes increasingly competitive with fossil fuels.

Energy storage solutions are critical for renewable adoption. Battery technology advances
enable better grid management and reliability. This addresses the intermittent nature of
solar and wind power.

Policy support and public awareness continue to drive the transition. Many countries have
set ambitious renewable energy targets for the coming decades.
"""

strategy_C = "by paragraph: split on double newlines (\n\n)"
reason_C = """
Articles are narrative text where each paragraph represents a complete idea.
Splitting on blank lines (double newlines) creates coherent, readable chunks.
Each chunk has full context and flows naturally.
This is ideal for RAG because retrieved chunks feel like real excerpts from the article.
Sentence splitting would make chunks too short and lose flow.
"""


chunks_C = [chunk.strip() for chunk in article_text.strip().split('\n\n') if chunk.strip()]

print("\n\nDocument C chunks:")
for i, chunk in enumerate(chunks_C, 1):
    print(f"\n--- Chunk {i} ---\n{chunk}")