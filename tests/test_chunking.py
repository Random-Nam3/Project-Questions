import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from RAG import chunking, vectorDB, vectorizer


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


class TestIncrementalHashSync(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.projects_root = os.path.join(self.temp_dir.name, "Projects")
        self.storage_root = os.path.join(self.temp_dir.name, "Storage")
        self.projectdb_dir = os.path.join(self.storage_root, "Projects")
        self.summary_db_dir = os.path.join(self.storage_root, "project_summary_dbs")
        os.makedirs(self.projects_root)
        os.makedirs(self.projectdb_dir)

        self.env_patch = patch.dict(
            os.environ,
            {
                "PROJECT_DIR": self.projects_root,
                "PROJECTDB_DIRECTORY": self.projectdb_dir,
                "VECTORDB_PATH": "VectorDB.txt",
                "PROJECT_SUMMARY_DB_DIR": self.summary_db_dir,
                "VECTORIZER_MODEL_NAME": "mock-model",
                "PROJECT_SELECTOR_MODELS": "mock-model",
            },
        )
        self.env_patch.start()

    def tearDown(self):
        self.env_patch.stop()
        self.temp_dir.cleanup()

    def _read_jsonl(self, file_path: str) -> list[dict]:
        if not os.path.exists(file_path):
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _write(self, rel_path: str, content: str) -> str:
        full_path = os.path.join(self.projects_root, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return full_path

    def test_incremental_sync_detects_add_modify_delete_and_unchanged(self):
        readme_path = self._write("DemoProj/README.md", "# DemoProj\nInitial readme.")
        a_path = self._write("DemoProj/a.py", "print('version 1')\n")
        b_path = self._write("DemoProj/b.py", "x = 42\n")

        with patch.object(
            vectorizer,
            "encode_document",
            side_effect=lambda doc, model_name=None: [float(len(doc))],
        ) as mock_encode:
            # 1. Initial sync indexes README + all 3 files (README.md, a.py, b.py)
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 4)

            db_path = vectorDB.get_project_db_path("DemoProj")
            summary_path = vectorDB.get_model_summary_db_path("mock-model")
            entries = self._read_jsonl(db_path)
            self.assertEqual({e["metadata"]["source"] for e in entries}, {readme_path, a_path, b_path})
            self.assertEqual(len(self._read_jsonl(summary_path)), 1)

            # 2. Re-run with no changes -> zero encode calls
            mock_encode.reset_mock()
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 0)

            # 3. Modify a.py -> only a.py is re-embedded and replaced (no duplicates)
            mock_encode.reset_mock()
            self._write("DemoProj/a.py", "print('version 2 with longer content')\n")
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 1)
            entries = self._read_jsonl(db_path)
            a_entries = [e for e in entries if e["metadata"]["source"] == a_path]
            self.assertEqual(len(a_entries), 1)
            self.assertEqual(chunking.read_chunk(a_entries[0]["metadata"]), "print('version 2 with longer content')\n")

            # 4. Add c.py -> only c.py is embedded
            mock_encode.reset_mock()
            c_path = self._write("DemoProj/c.py", "def helper(): return 1\n")
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 1)
            entries = self._read_jsonl(db_path)
            self.assertEqual({e["metadata"]["source"] for e in entries}, {readme_path, a_path, b_path, c_path})

            # 5. Delete b.py -> removed from DB with zero encode calls
            mock_encode.reset_mock()
            os.remove(b_path)
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 0)
            entries = self._read_jsonl(db_path)
            self.assertEqual({e["metadata"]["source"] for e in entries}, {readme_path, a_path, c_path})

            # 6. Update README -> replaces summary entry (still 1 summary) + updates README chunk
            mock_encode.reset_mock()
            self._write("DemoProj/README.md", "# DemoProj\nUpdated readme description.")
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 2)  # 1 summary + 1 README.md file chunk
            summaries = self._read_jsonl(summary_path)
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0]["metadata"]["project_name"], "DemoProj")

            # 7. Delete entire project -> removes project DB folder and summary entry
            mock_encode.reset_mock()
            shutil.rmtree(os.path.join(self.projects_root, "DemoProj"))
            chunking.run_discovery_update()
            self.assertEqual(mock_encode.call_count, 0)
            self.assertEqual(vectorDB.get_project_names(), [])
            self.assertEqual(self._read_jsonl(summary_path), [])


if __name__ == "__main__":
    unittest.main()
