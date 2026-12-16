import os
import tempfile
import unittest
from unittest.mock import patch

from RAG import chunking


class TestChunking(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_temp_file(self, name: str, content: str) -> str:
        file_path = os.path.join(self.temp_dir.name, name)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return file_path

    def test_empty_file_returns_no_chunks(self):
        file_path = self._write_temp_file("empty.txt", "")
        chunks = chunking.create_chunks(file_path, "test-project")
        self.assertEqual(chunks, [])

    def test_short_file_single_chunk_roundtrip(self):
        content = "Hello world!\nThis is a short project file.\n"
        file_path = self._write_temp_file("short.txt", content)

        chunks = chunking.create_chunks(file_path, "test-project")

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk["page_content"], content)
        self.assertEqual(chunk["metadata"]["source"], file_path)
        self.assertEqual(chunk["metadata"]["project_name"], "test-project")
        self.assertEqual(chunk["metadata"]["chunk_index"], 0)
        self.assertEqual(chunk["metadata"]["offset"], 0)
        self.assertEqual(chunk["metadata"]["size"], len(content))
        self.assertEqual(chunking.read_chunk(chunk["metadata"]), content)

    def test_exact_chunk_size_produces_single_chunk(self):
        content = "a" * chunking.CHUNK_SIZE
        file_path = self._write_temp_file("exact.txt", content)

        chunks = chunking.create_chunks(file_path, "test-project")

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page_content"], content)
        self.assertEqual(chunking.read_chunk(chunks[0]["metadata"]), content)

    def test_large_file_multiple_chunks_overlap_and_roundtrip(self):
        # Build distinct numbered lines totaling well over 2 * CHUNK_SIZE characters
        lines = [f"Line {i:04d}: the quick brown fox jumps over the lazy dog.\n" for i in range(100)]
        content = "".join(lines)
        self.assertGreater(len(content), chunking.CHUNK_SIZE * 2)

        file_path = self._write_temp_file("large.txt", content)
        chunks = chunking.create_chunks(file_path, "test-project")

        self.assertGreater(len(chunks), 2)

        # Verify indices, round-trip reading, and exact overlap between adjacent chunks
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk["metadata"]["chunk_index"], i)
            self.assertEqual(
                chunking.read_chunk(chunk["metadata"]),
                chunk["page_content"],
                f"read_chunk mismatch on chunk {i}",
            )
            if i > 0:
                prev_text = chunks[i - 1]["page_content"]
                curr_text = chunk["page_content"]
                self.assertEqual(
                    prev_text[-chunking.CHUNK_OVERLAP :],
                    curr_text[: chunking.CHUNK_OVERLAP],
                    f"overlap mismatch between chunk {i - 1} and {i}",
                )

        # Verify the first chunk starts at the beginning and the last chunk reaches the end
        self.assertTrue(content.startswith(chunks[0]["page_content"]))
        self.assertTrue(content.endswith(chunks[-1]["page_content"]))

    def test_multibyte_utf8_roundtrip(self):
        # Multi-byte UTF-8 characters (2-, 3-, and 4-byte code points)
        line = "café — résumé 🚀 日本語\n"
        content = line * 150
        self.assertGreater(len(content), chunking.CHUNK_SIZE)

        file_path = self._write_temp_file("utf8.txt", content)
        chunks = chunking.create_chunks(file_path, "test-project")

        self.assertGreater(len(chunks), 1)
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk["metadata"]["size"], len(chunk["page_content"]))
            self.assertEqual(
                chunking.read_chunk(chunk["metadata"]),
                chunk["page_content"],
                f"UTF-8 read_chunk mismatch on chunk {i}",
            )

    def test_binary_file_is_skipped(self):
        file_path = os.path.join(self.temp_dir.name, "binary.bin")
        with open(file_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n\x00\x00\xff\xfe\xfd")

        chunks = chunking.create_chunks(file_path, "test-project")
        self.assertEqual(chunks, [])

    def test_missing_file_is_skipped(self):
        missing_path = os.path.join(self.temp_dir.name, "does_not_exist.txt")
        chunks = chunking.create_chunks(missing_path, "test-project")
        self.assertEqual(chunks, [])

    def test_file_exceeding_max_size_is_skipped(self):
        file_path = self._write_temp_file("too_big.txt", "a" * 101)
        with patch.object(chunking, "MAX_FILE_SIZE", 100):
            chunks = chunking.create_chunks(file_path, "test-project")
        self.assertEqual(chunks, [])

    def test_file_at_exact_max_size_is_chunked(self):
        content = "a" * 100
        file_path = self._write_temp_file("exact_max.txt", content)
        with patch.object(chunking, "MAX_FILE_SIZE", 100):
            chunks = chunking.create_chunks(file_path, "test-project")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page_content"], content)

    def test_collect_project_files_respects_gitignore(self):
        root = self.temp_dir.name
        os.makedirs(os.path.join(root, "RAG", "Storage", "Projects"), exist_ok=True)
        os.makedirs(os.path.join(root, "src", "sub"), exist_ok=True)
        os.makedirs(os.path.join(root, "build"), exist_ok=True)
        os.makedirs(os.path.join(root, "src", "build"), exist_ok=True)
        os.makedirs(os.path.join(root, "ignored_dir"), exist_ok=True)

        self._write_temp_file(
            ".gitignore",
            "\n".join([
                "# comment",
                ".env",
                "RAG/Storage/*",
                "*.log",
                "!important.log",
                "*.py[cod]",
                "/build/",
                "ignored_dir/",
            ]) + "\n",
        )
        # Nested .gitignore inside src/
        self._write_temp_file(os.path.join("src", ".gitignore"), "secret.txt\n")

        # Should be IGNORED
        self._write_temp_file(".env", "SECRET=1")
        self._write_temp_file(os.path.join("RAG", "Storage", "summaries_db.txt"), "db")
        self._write_temp_file(os.path.join("RAG", "Storage", "Projects", "VectorDB.txt"), "db")
        self._write_temp_file("debug.log", "log")
        self._write_temp_file(os.path.join("src", "app.pyc"), "bytecode")
        self._write_temp_file(os.path.join("build", "out.txt"), "build artifact")
        self._write_temp_file(os.path.join("ignored_dir", "hidden.py"), "hidden")
        self._write_temp_file(os.path.join("src", "secret.txt"), "nested ignored")

        # Should be INCLUDED
        self._write_temp_file("main.py", "print('hi')")
        self._write_temp_file("important.log", "keep me")
        self._write_temp_file(os.path.join("src", "build", "keep.py"), "not root /build/")
        self._write_temp_file(os.path.join("src", "sub", "helper.py"), "def f(): pass")

        collected = {
            os.path.relpath(p, root).replace(os.sep, "/")
            for p in chunking.collect_project_files(root)
        }

        self.assertIn("main.py", collected)
        self.assertIn("important.log", collected)
        self.assertIn("src/build/keep.py", collected)
        self.assertIn("src/sub/helper.py", collected)

        self.assertNotIn(".env", collected)
        self.assertNotIn("RAG/Storage/summaries_db.txt", collected)
        self.assertNotIn("RAG/Storage/Projects/VectorDB.txt", collected)
        self.assertNotIn("debug.log", collected)
        self.assertNotIn("src/app.pyc", collected)
        self.assertNotIn("build/out.txt", collected)
        self.assertNotIn("ignored_dir/hidden.py", collected)
        self.assertNotIn("src/secret.txt", collected)


if __name__ == "__main__":
    unittest.main()
