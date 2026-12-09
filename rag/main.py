import re
import numpy as np
import torch

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


PDF_PATH = "documents/Machine_Learning_Knowledge_Base.pdf"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GENERATION_MODEL = "google/flan-t5-base"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3


# 2. LOAD MODELS

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)
print("Loading answer generation model...")
tokenizer = AutoTokenizer.from_pretrained(
    GENERATION_MODEL
)
model = AutoModelForSeq2SeqLM.from_pretrained(
    GENERATION_MODEL
)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = model.to(device)

print("Models loaded successfully!")
print("Using device:", device)


# 3. READ PDF

def read_pdf(pdf_path):

    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"

    if not text.strip():

        raise ValueError(
            "No readable text found in PDF."
        )

    return text


# 4. SPLIT TEXT INTO CHUNKS

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    text = re.sub(r"\s+", " ", text).strip()

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:

            chunks.append(chunk)

        if end >= len(text):

            break

        start = end - overlap

    return chunks


# 5. CREATE EMBEDDINGS

def create_embeddings(chunks):

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True
    )

    return embeddings


# 6. RETRIEVE RELEVANT CHUNKS

def retrieve_chunks(
    question,
    chunks,
    chunk_embeddings,
    top_k=TOP_K
):

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        question_embedding,
        chunk_embeddings
    )[0]

    best_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    retrieved_chunks = []

    for index in best_indices:

        retrieved_chunks.append({
            "text": chunks[index],
            "score": float(similarities[index])
        })

    return retrieved_chunks


# 7. GENERATE ANSWER

def generate_answer(question, retrieved_chunks):

    context = "\n\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    prompt = f"""
Answer the question using only the context below.

If the answer is not present in the context,
say "I could not find the answer in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


# 8. BUILD RAG KNOWLEDGE BASE

def build_knowledge_base(pdf_path):

    print("\nReading PDF...")

    text = read_pdf(pdf_path)

    print("PDF extracted successfully!")

    print("\nSplitting text into chunks...")

    chunks = split_text(text)

    print("Total chunks:", len(chunks))

    print("\nCreating embeddings...")

    chunk_embeddings = create_embeddings(chunks)

    print("Embeddings created successfully!")

    return chunks, chunk_embeddings


# 9. QUESTION ANSWERING--

def ask_question(
    question,
    chunks,
    chunk_embeddings
):

    retrieved_chunks = retrieve_chunks(
        question,
        chunks,
        chunk_embeddings
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\nRetrieved Chunks:")

    for i, chunk in enumerate(retrieved_chunks, start=1):

        print(f"\nChunk {i}")
        print("Similarity:", round(chunk["score"], 4))
        print(chunk["text"])

    print("\nAnswer:")
    print(answer)

# 10. MAIN FUNCTION

def main():

    print("=" * 50)
    print("       SIMPLE PDF BASED RAG SYSTEM")
    print("=" * 50)

    try:

        chunks, chunk_embeddings = build_knowledge_base(
            PDF_PATH
        )

        print("\nKnowledge base is ready!")
        print("\nAsk questions about your PDF.")
        print("Type 'exit' to stop.")

        while True:

            question = input("\nYour question: ").strip()

            if question.lower() == "exit":
                print("RAG system stopped.")
                break

            if not question:
                print("Please enter a question.")
                continue

            ask_question(
                question,
                chunks,
                chunk_embeddings
            )

            print("\n" + "-" * 50)

    except FileNotFoundError:
        print(f"PDF file not found: {PDF_PATH}")

    except Exception as error:
        print("Error:", error)



if __name__ == "__main__":

    main()