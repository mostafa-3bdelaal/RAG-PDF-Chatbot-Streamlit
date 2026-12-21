# PDF Question Answering with RAG

Upload a PDF and ask questions about it. Answers are generated only from the content of the uploaded document, so the model does not answer from its own knowledge.

**Live demo:** https://mostafa-3bdelaal--rag-pdf-chatbot-app.streamlit.app

## How it works

1. The PDF is uploaded and its text is extracted with PyPDF.
2. The text is split into chunks of 500 characters with 100 characters of overlap.
3. Each chunk is embedded with FastEmbed and stored in a Chroma vector store.
4. The question is embedded and the most similar chunks are retrieved.
5. A Groq-hosted LLM (`openai/gpt-oss-120b`) answers using only those chunks.

## Tech stack

- Streamlit for the interface
- LangChain for the retrieval chain
- FastEmbed for embeddings, Chroma as the vector store
- Groq API for generation

## Project structure

```
app.py            # the whole app: upload, indexing, retrieval chain, chat
requirements.txt  # dependencies
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file next to `app.py` with your Groq key:

```
GROQ_API_KEY=your_key_here
```

Get a key from https://console.groq.com/keys, then start the app:

```bash
streamlit run app.py
```

## Using it

1. Upload a PDF in the sidebar area at the top of the page.
2. Wait for "PDF uploaded successfully".
3. Ask a question in the chat box. The answer appears with the source chunks it was built from.

If the question is not covered by the document, the app replies "I don't know" instead of guessing.

## Notes and limitations

- One document at a time; the vector store is rebuilt for every upload, so large PDFs take a few seconds to index.
- Answers are capped at 512 tokens.
- The prompt is in English, so questions in other languages work best when phrased in English.
