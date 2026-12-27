# rag-learning-lab
A hands-on, local-first RAG pipeline for learning retrieval-augmented generation.

This small project shows each step of a retrieval-augmented generation (RAG)
workflow. It uses a transparent TF-IDF retriever and supports both a local
extractive answer mode and optional LLM generation through an
OpenAI-compatible chat-completions API. The default mode needs no API key or
third-party package.

## Quick start

Requires Python 3.10 or newer.

```bash
python rag_pipeline.py --question "What is retrieval-augmented generation?"
```

Try another question or change how many chunks are retrieved:

```bash
python rag_pipeline.py --question "Why split documents into chunks?" --top-k 3
```

Point it at your own `.txt` or `.md` files:

```bash
python rag_pipeline.py --docs ./my-notes --question "What do my notes say about embeddings?"
```

To generate answers with an LLM, set an API key and pass `--llm`:

```bash
# PowerShell
$env:OPENAI_API_KEY = "your-api-key"
python rag_pipeline.py --llm --question "What is retrieval-augmented generation?"
```

The default model is `gpt-4o-mini`. Override it with `--model` or
`OPENAI_MODEL`. For a compatible API, set `--base-url` or `OPENAI_BASE_URL`.
LLM mode sends the question and retrieved document chunks to that API; the
default extractive mode keeps processing local.

To generate answers with a local Ollama model, start Ollama and pass `--ollama`:

```bash
ollama pull llama3.2
python rag_pipeline.py --ollama --question "What is retrieval-augmented generation?"
```

The default local model is `llama3.2`. Override it with `--model` or
`OLLAMA_MODEL`. If Ollama is running on another host or port, set `--ollama-url`
or `OLLAMA_HOST`.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## What happens in the pipeline?

1. **Load** Markdown and text files from a directory.
2. **Chunk** each document into overlapping word windows. Overlap keeps some
   context from being lost at chunk boundaries.
3. **Index** chunks using TF-IDF term weights.
4. **Retrieve** the top matching chunks with cosine similarity.
5. **Generate** an answer from the retrieved context with the optional LLM,
   including source citations. Without `--llm`, select the best-matching
   sentence locally as an extractive fallback.

The implementation is in `rag_pipeline.py`, with a tiny sample corpus in
`data/`. Read the code in pipeline order and adjust `--chunk-size`,
`--overlap`, and `--top-k` to see how retrieval changes.

## Limitations and next experiments

This project is a teaching baseline, not a production search system. TF-IDF
matches words rather than meaning, and generated answers depend on the
configured API and retrieved context. Useful next steps are to swap in
embedding-based retrieval, compare chunking strategies, and evaluate retrieval
with a small set of question/answer pairs.
