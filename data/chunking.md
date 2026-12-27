# Chunking documents

Chunking breaks long documents into smaller passages before indexing them.
The chunks should be large enough to preserve useful context and small enough
to retrieve precisely. Headings, paragraphs, token limits, and document
structure can all guide chunk boundaries.

Overlapping chunks share some text. The shared words reduce the chance that a
useful fact is split across two chunks and becomes hard to retrieve. Too much
overlap creates duplicate results and increases index size, so it is a
trade-off worth testing.

# Evaluating retrieval

Top-k is the number of passages returned for a question. A small k keeps
irrelevant context out of the prompt; a larger k may improve recall but can
add noise. Build a set of representative questions and check whether the
passages that contain their answers appear near the top of the results.
