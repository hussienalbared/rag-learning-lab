import unittest
from io import BytesIO
from unittest.mock import patch

from rag_pipeline import (
    Chunk,
    LLMError,
    OllamaChatGenerator,
    OpenAIChatGenerator,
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

    def test_pipeline_uses_generator_for_retrieved_context(self):
        class FakeGenerator:
            def generate(self, query, results):
                self.query = query
                self.results = results
                return "Generated answer [guide.md#chunk-1]"

        generator = FakeGenerator()
        pipeline = RAGPipeline(
            [Chunk("guide.md", 0, "RAG retrieves relevant documents.")],
            generator,
        )

        answer, results = pipeline.ask("What does RAG retrieve?")

        self.assertEqual(answer, "Generated answer [guide.md#chunk-1]")
        self.assertEqual(generator.query, "What does RAG retrieve?")
        self.assertEqual(generator.results, results)

    def test_pipeline_does_not_call_generator_without_retrieved_context(self):
        class FakeGenerator:
            def generate(self, query, results):
                raise AssertionError("Generator should not run without evidence")

        pipeline = RAGPipeline(
            [Chunk("guide.md", 0, "RAG retrieves relevant documents.")],
            FakeGenerator(),
        )

        answer, results = pipeline.ask("volcanoes")

        self.assertEqual(answer, "I couldn't find a matching passage in the documents.")
        self.assertEqual(results, [])


class OpenAIChatGeneratorTests(unittest.TestCase):
    def test_sends_retrieved_chunks_and_returns_completion(self):
        response = BytesIO(
            b'{"choices":[{"message":{"content":"RAG uses retrieval [guide.md#chunk-1]."}}]}'
        )
        generator = OpenAIChatGenerator(
            "test-key", "test-model", "https://example.com/v1"
        )

        with patch("rag_lab.generators.urlopen", return_value=response) as urlopen_mock:
            answer = generator.generate(
                "What is RAG?",
                [SearchResult(Chunk("guide.md", 0, "RAG retrieves documents."), 0.8)],
            )

        self.assertEqual(answer, "RAG uses retrieval [guide.md#chunk-1].")
        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.com/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertIn(b"RAG retrieves documents.", request.data)

    def test_rejects_malformed_completion_response(self):
        response = BytesIO(b'{"choices":[]}')
        generator = OpenAIChatGenerator("test-key", "test-model", "https://example.com/v1")

        with patch("rag_lab.generators.urlopen", return_value=response):
            with self.assertRaises(LLMError):
                generator.generate("What is RAG?", [])


class OllamaChatGeneratorTests(unittest.TestCase):
    def test_sends_retrieved_chunks_and_returns_completion(self):
        response = BytesIO(
            b'{"message":{"content":"RAG uses retrieval [guide.md#chunk-1]."}}'
        )
        generator = OllamaChatGenerator(
            "llama3.2", "http://localhost:11434"
        )

        with patch("rag_lab.generators.urlopen", return_value=response) as urlopen_mock:
            answer = generator.generate(
                "What is RAG?",
                [SearchResult(Chunk("guide.md", 0, "RAG retrieves documents."), 0.8)],
            )

        self.assertEqual(answer, "RAG uses retrieval [guide.md#chunk-1].")
        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertIn(b'"model": "llama3.2"', request.data)
        self.assertIn(b'"stream": false', request.data)
        self.assertIn(b"RAG retrieves documents.", request.data)

    def test_rejects_malformed_completion_response(self):
        response = BytesIO(b'{"done":true}')
        generator = OllamaChatGenerator()

        with patch("rag_lab.generators.urlopen", return_value=response):
            with self.assertRaises(LLMError):
                generator.generate("What is RAG?", [])


if __name__ == "__main__":
    unittest.main()
