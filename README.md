# PDF Q&A with RAG

Ask questions about any PDF and get answers built only from that document. Upload a file, the app chunks it, embeds it, indexes it in a vector store, and answers each question from the retrieved passages.

**Live demo:** https://mostafa-3bdelaal--rag-pdf-chatbot-app.streamlit.app (free tier, so the first load can take ~30 seconds while it wakes)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-retrieval%20chain-1C3C3C)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-FF6B35)
![Groq](https://img.shields.io/badge/Groq-LLaMA%20%2F%20gpt--oss-F55036)

## What it does

1. You upload a PDF.
2. `PyPDFLoader` extracts the text.
3. `RecursiveCharacterTextSplitter` cuts it into 500-character chunks with 100 characters of overlap, so no answer is split across a boundary.
4. FastEmbed turns each chunk into a vector; Chroma stores them and serves similarity search.
5. The question retrieves the closest chunks, and a LangChain `create_retrieval_chain` sends them to the LLM inside a strict prompt: answer from the context, otherwise say "I don't know".
6. The answer is rendered in the Streamlit page.

The prompt is deliberately closed-book outside the retrieved context. The model is not allowed to answer from its own knowledge, which is what makes the answers traceable to the PDF.

## Stack

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit | Single-file app, instant deploy |
| PDF parsing | PyPDFLoader (pypdf) | Handles multi-page PDFs page by page |
| Chunking | RecursiveCharacterTextSplitter | Keeps paragraphs and sentences intact |
| Embeddings | FastEmbed | Runs on CPU, no GPU and no embedding API bill |
| Vector store | Chroma | Local persistence, one line to build from documents |
| Orchestration | LangChain retrieval chain | Separates retriever from document chain |
| LLM | Groq API, OpenAI-compatible endpoint | Fast inference at low cost |

## Run it

```bash
git clone https://github.com/mostafa-3bdelaal/RAG-PDF-Chatbot-Streamlit.git
cd RAG-PDF-Chatbot-Streamlit
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key_here
```

Then:

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, upload a PDF, and ask a question.

## Project structure

```
app.py               # UI, RAG pipeline, retrieval chain
requirements.txt     # pinned deps (chromadb 0.4.24, numpy 1.26.4)
.devcontainer/       # dev container config
```

## Design notes

- **Chunk size 500 / overlap 100.** Small enough that a retrieved chunk fits comfortably in the prompt, large enough to hold a full argument. The overlap stops a sentence that straddles two chunks from losing its meaning.
- **CPU embeddings.** FastEmbed avoids a second API dependency and keeps the app free to run.
- **Index rebuilt per upload.** Fine for a single-document demo; a production version would key the collection by document hash and reuse it.

## Limitations

- One PDF at a time, and no chat memory between questions.
- Scanned PDFs without a text layer return nothing; an OCR pass would be needed.
- No citation of page numbers yet. The retrieved chunks are in the chain's response, so showing them is the next step.

## Author

Mostafa Ahmed, AI engineer (RAG, LLM apps, computer vision).
