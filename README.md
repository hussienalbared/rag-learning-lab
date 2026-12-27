# rag-learning-lab
A hands-on, local-first RAG pipeline for learning retrieval-augmented generation.

This small project shows each step of a retrieval-augmented generation (RAG)
workflow without requiring an API key, model download, or third-party package.
It uses a transparent TF-IDF retriever and a simple extractive answer step, so
you can inspect how retrieved text grounds an answer before plugging in an LLM.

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
5. **Answer** by selecting the best-matching sentence from retrieved context
   and showing its source. This intentionally simple extractive step is a
   stand-in for an LLM generator; it will not paraphrase or reason.

The implementation is in `rag_pipeline.py`, with a tiny sample corpus in
`data/`. Read the code in pipeline order and adjust `--chunk-size`,
`--overlap`, and `--top-k` to see how retrieval changes.

## Limitations and next experiments

This project is a teaching baseline, not a production search system. TF-IDF
matches words rather than meaning, and the extractive answer stage is not a
generative language model. Useful next steps are to swap in embedding-based
retrieval, add a real LLM behind a generator interface, compare chunking
strategies, and evaluate retrieval with a small set of question/answer pairs.
