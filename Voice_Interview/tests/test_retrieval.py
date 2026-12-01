import unittest

from reachy_interview.rag import split_documents
from reachy_interview.settings import RagSettings, WhisperSettings


class RetrievalTests(unittest.TestCase):
    def test_offsets_reference_original_text(self):
        text = "\n자소서\n  음성 인식 프로젝트. 모델별 정확도를 비교했다.\n\n채용 공고\n한국어 음성 서비스 개발.\n"
        chunks = split_documents(text, RagSettings(chunk_size=15, chunk_overlap=3))
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            start = chunk.metadata["source_start"] + chunk.metadata["start_index"]
            self.assertGreaterEqual(chunk.metadata["start_index"], 0)
            self.assertEqual(text[start:start + len(chunk.page_content)], chunk.page_content)

    def test_invalid_tuning_values_are_rejected(self):
        with self.assertRaises(ValueError):
            RagSettings(chunk_size=50, chunk_overlap=50)
        with self.assertRaises(ValueError):
            WhisperSettings(vad_threshold=1.2)


if __name__ == "__main__":
    unittest.main()
