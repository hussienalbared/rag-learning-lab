# Retrieval-augmented generation

Retrieval-augmented generation, or RAG, combines information retrieval with
text generation. A system first searches a knowledge source for passages that
are relevant to a question. It then supplies those passages to a language
model as context, which can help ground the response in the supplied material.

RAG is useful when answers should use a private or frequently updated
collection of documents. Retrieval can make relevant evidence available at
question time without placing every document in a model's prompt.

# Retrieval and embeddings

An embedding is a list of numbers that represents the meaning of a piece of
text. Texts with similar meanings can have nearby vectors even when they use
different words. A vector database can efficiently find nearby vectors.

This learning project uses TF-IDF instead of embeddings. TF-IDF gives more
weight to terms that are frequent in one chunk but uncommon across the corpus.
It is easy to inspect, but it matches exact words and does not understand
synonyms or semantic similarity.
