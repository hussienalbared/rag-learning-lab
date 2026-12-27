# rag-learning-lab
A hands-on, local-first RAG pipeline for learning retrieval-augmented generation.

This project shows each stage of a retrieval-augmented generation (RAG)
workflow using LangChain components:

- a local extractive answer mode that needs no model or API key;
- a local Ollama model for private, on-device generation;
- an OpenAI-compatible API for hosted or compatible model servers.

The LangChain BM25 retrieval step is lightweight and easy to inspect, so you
can see exactly which document chunks are supplied as context.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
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

### Ollama setup

1. Install Ollama from <https://ollama.com/>.
2. Start the Ollama application or service.
3. Download a chat-capable model:
   ```bash
   ollama pull llama3.2
   ```
4. List downloaded models:
   ```bash
   ollama list
   ```
5. Ask a question against the local corpus:
   ```bash
   python rag_pipeline.py --ollama --model llama3.2 --question "What is RAG?"
   ```

Ollama exposes a server at `http://localhost:11434` by default. The pipeline
sends retrieved chunks to Ollama's `/api/chat` endpoint with streaming disabled.
No `OPENAI_API_KEY` is needed. Requests stay on the configured local server,
although downloaded model weights and Ollama runtime behavior are managed by
Ollama itself.

Useful model and hardware considerations:

- smaller models such as `llama3.2` are easier to run on limited hardware;
- larger models usually improve answer quality but require more memory;
- generation speed depends on CPU/GPU support and available RAM;
- `--top-k` controls how much context is sent to the model;
- use `--chunk-size` and `--overlap` to tune retrieval context boundaries;
- if Ollama runs elsewhere, set `--ollama-url http://host:11434`.

Try a model without adding it to the code:

```bash
python rag_pipeline.py --ollama --model mistral --question "Summarize chunk overlap"
```

Pull that model first with `ollama pull mistral`.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```text
rag_lab/
  models.py       Data models: Chunk and SearchResult
  text_utils.py   LangChain TextLoader and text splitting
  retriever.py    LangChain BM25 retrieval
  generators.py   LangChain prompts and Ollama/OpenAI chat models
  pipeline.py     Coordinates loading, chunking, retrieval, and generation
  cli.py          Command-line parsing and output
rag_pipeline.py   Backward-compatible entry point and imports
tests/            Unit tests for each stage
```

## What happens in the pipeline?

1. **Load** Markdown and text files from a directory.
2. **Chunk** each document into overlapping word windows. Overlap keeps some
   context from being lost at chunk boundaries.
3. **Index** chunks with LangChain's BM25 retriever.
4. **Retrieve** the top matching chunks using BM25 keyword ranking.
5. **Generate** an answer from the retrieved context with the optional LLM,
   including source citations. Without `--llm`, select the best-matching
   sentence locally as an extractive fallback.

The implementation is in the `rag_lab` package, with a tiny sample corpus in
`data/`. You can follow the stages in order: `text_utils.py`, `retriever.py`,
then `generators.py` and `pipeline.py`. The root `rag_pipeline.py` remains as
a familiar entry point; running it starts `rag_lab.cli.main`.

## Limitations and next experiments

This project is a teaching baseline, not a production search system. BM25
matches terms rather than meaning, and generated answers depend on the
configured chat model and retrieved context. Useful next steps are to swap in
embedding-based LangChain retrieval, compare chunking strategies, and evaluate
retrieval with a small set of question/answer pairs.
