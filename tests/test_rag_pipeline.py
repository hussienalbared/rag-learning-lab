import unittest

from rag_pipeline import (
    Chunk,
    RAGPipeline,
    SearchResult,
    TfidfRetriever,
    chunk_text,
    extractive_answer,
)


class ChunkTextTests(unittest.TestCase):
    def test_chunks_keep_overlap_and_source_order(self):
        chunks = chunk_text("one two three four five six", "notes.txt", 4, 2)

        self.assertEqual([chunk.text for chunk in chunks], [
            "one two three four",
            "three four five six",
        ])
        self.assertEqual([chunk.index for chunk in chunks], [0, 1])
        self.assertTrue(all(chunk.source == "notes.txt" for chunk in chunks))

    def test_invalid_chunk_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("words", "notes.txt", 0, 0)
        with self.assertRaises(ValueError):
            chunk_text("words", "notes.txt", 3, 3)


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = TfidfRetriever([
            Chunk("animals.md", 0, "Cats are small furry pets"),
            Chunk("space.md", 0, "Planets orbit stars in space"),
        ])

    def test_retrieves_relevant_chunk_first(self):
        results = self.retriever.search("cats furry space", top_k=2)

        self.assertEqual(results[0].chunk.source, "animals.md")
        self.assertGreater(results[0].score, results[1].score)

    def test_empty_and_invalid_queries_are_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search("!!!")
        with self.assertRaises(ValueError):
            self.retriever.search("cats", top_k=0)

    def test_unmatched_query_returns_no_results(self):
        self.assertEqual(self.retriever.search("volcanoes"), [])


class AnswerTests(unittest.TestCase):
    def test_answer_is_selected_from_retrieved_context(self):
        chunk = Chunk("guide.md", 0, "RAG retrieves documents. It grounds answers.")
        answer = extractive_answer("RAG grounds answers", [SearchResult(chunk, 0.8)])

        self.assertEqual(answer, "It grounds answers.")

    def test_pipeline_handles_unmatched_question(self):
        pipeline = RAGPipeline([Chunk("guide.md", 0, "RAG retrieves relevant documents.")])

        answer, results = pipeline.ask("volcanoes")

        self.assertEqual(answer, "I couldn't find a matching passage in the documents.")
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
