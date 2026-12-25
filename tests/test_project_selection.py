import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import constants
import interface
from RAG import chunking, vectorDB, vectorizer


class TestSelectorConfig(unittest.TestCase):
    def test_default_fallback_when_selector_models_empty(self):
        with patch.multiple(
            constants,
            VECTORIZER_MODEL_NAME="model-a",
            PROJECT_SELECTOR_MODELS=[],
        ):
            self.assertEqual(vectorizer.get_selector_model_weights(), [("model-a", 1.0)])

    def test_parse_models_and_optional_weights(self):
        with patch.object(
            constants,
            "PROJECT_SELECTOR_MODELS",
            ["m1", ("m2", 2.5), ("m3", 0.5)],
        ):
            self.assertEqual(
                vectorizer.get_selector_model_weights(),
                [("m1", 1.0), ("m2", 2.5), ("m3", 0.5)],
            )

    def test_duplicate_or_invalid_weights_raise(self):
        with patch.object(constants, "PROJECT_SELECTOR_MODELS", ["m1", "m1"]):
            with self.assertRaises(ValueError):
                vectorizer.get_selector_model_weights()

        with patch.object(constants, "PROJECT_SELECTOR_MODELS", [("m1", 0)]):
            with self.assertRaises(ValueError):
                vectorizer.get_selector_model_weights()

    def test_min_margin_validation(self):
        with patch.object(constants, "PROJECT_SELECTOR_MIN_MARGIN", 0.1):
            self.assertAlmostEqual(vectorizer.get_selector_min_margin(), 0.1)

        with patch.object(constants, "PROJECT_SELECTOR_MIN_MARGIN", 1.0):
            with self.assertRaises(ValueError):
                vectorizer.get_selector_min_margin()

        with patch.object(constants, "PROJECT_SELECTOR_MIN_MARGIN", -0.05):
            with self.assertRaises(ValueError):
                vectorizer.get_selector_min_margin()


class TestConsensusVoting(unittest.TestCase):
    def setUp(self):
        self.weights = [("m1", 1.0), ("m2", 1.0), ("m3", 1.0)]

    def test_unanimous_selection(self):
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.2},
            "m2": {"A": 0.8, "B": 0.5, "C": 0.1},
            "m3": {"A": 0.7, "B": 0.3, "C": 0.2},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "A")
        self.assertEqual(res.votes, {"A": 3.0})
        self.assertEqual(res.total_votes_cast, 3.0)

    def test_majority_selection(self):
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.1},
            "m2": {"A": 0.8, "B": 0.5, "C": 0.2},
            "m3": {"B": 0.9, "A": 0.4, "C": 0.1},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "A")
        self.assertEqual(res.votes, {"A": 2.0, "B": 1.0})

    def test_three_way_tie_ends_early(self):
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.1},
            "m2": {"B": 0.9, "C": 0.4, "A": 0.1},
            "m3": {"C": 0.9, "A": 0.4, "B": 0.1},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "tie")
        self.assertIsNone(res.project_name)
        self.assertIsNone(res.project_db_path)
        self.assertEqual(res.candidates, ["A", "B", "C"])

    def test_two_way_tie_when_third_abstains(self):
        # m3 has scaled margin = (0.52 - 0.50) / (0.52 - 0.10) = 0.0476 < 0.1 -> abstains
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.1},
            "m2": {"B": 0.9, "A": 0.4, "C": 0.1},
            "m3": {"A": 0.52, "B": 0.50, "C": 0.10},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertTrue(res.per_model["m3"]["abstained"])
        self.assertEqual(res.status, "tie")
        self.assertIsNone(res.project_name)
        self.assertEqual(res.candidates, ["A", "B"])
        self.assertEqual(res.total_votes_cast, 2.0)

    def test_single_confident_voter_wins_when_others_abstain(self):
        # m1 and m2 abstain (< 0.1 scaled margin); m3 votes confidently for C
        scores = {
            "m1": {"A": 0.51, "B": 0.50, "C": 0.10},
            "m2": {"B": 0.52, "A": 0.50, "C": 0.10},
            "m3": {"C": 0.90, "A": 0.40, "B": 0.10},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertTrue(res.per_model["m1"]["abstained"])
        self.assertTrue(res.per_model["m2"]["abstained"])
        self.assertFalse(res.per_model["m3"]["abstained"])
        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "C")
        self.assertEqual(res.votes, {"C": 1.0})

    def test_all_abstained_ends_early(self):
        scores = {
            "m1": {"A": 0.51, "B": 0.50, "C": 0.10},
            "m2": {"B": 0.52, "A": 0.50, "C": 0.10},
            "m3": {"C": 0.51, "A": 0.49, "B": 0.10},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "all_abstained")
        self.assertIsNone(res.project_name)
        self.assertEqual(res.candidates, ["A", "B", "C"])
        self.assertEqual(res.total_votes_cast, 0.0)

    def test_exact_internal_tie_abstains_even_with_zero_margin(self):
        scores = {
            "m1": {"A": 0.5, "B": 0.5, "C": 0.1},
        }
        res = vectorDB.tally_consensus_votes(scores, [("m1", 1.0)], min_margin=0.0)
        self.assertEqual(res.status, "all_abstained")
        self.assertTrue(res.per_model["m1"]["abstained"])

    def test_single_project_selects_without_abstaining(self):
        scores = {
            "m1": {"OnlyProj": 0.2},
            "m2": {"OnlyProj": 0.3},
            "m3": {"OnlyProj": 0.4},
        }
        res = vectorDB.tally_consensus_votes(scores, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "OnlyProj")

    def test_empty_projects_returns_no_projects(self):
        res = vectorDB.tally_consensus_votes({}, self.weights, min_margin=0.1)
        self.assertEqual(res.status, "no_projects")
        self.assertIsNone(res.project_name)

    def test_weighted_votes_resolve_otherwise_tied_panel(self):
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.1},
            "m2": {"B": 0.9, "A": 0.4, "C": 0.1},
        }
        res = vectorDB.tally_consensus_votes(
            scores, [("m1", 2.0), ("m2", 1.0)], min_margin=0.1
        )
        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "A")

    def test_tally_uses_constants_min_margin_when_omitted(self):
        # m3 scaled margin = (0.55 - 0.50) / (0.55 - 0.10) = 0.111
        scores = {
            "m1": {"A": 0.9, "B": 0.4, "C": 0.1},
            "m2": {"B": 0.9, "A": 0.4, "C": 0.1},
            "m3": {"A": 0.55, "B": 0.50, "C": 0.10},
        }
        with patch.object(constants, "PROJECT_SELECTOR_MIN_MARGIN", 0.15):
            res_high = vectorDB.tally_consensus_votes(scores, self.weights)
        self.assertTrue(res_high.per_model["m3"]["abstained"])
        self.assertEqual(res_high.status, "tie")

        with patch.object(constants, "PROJECT_SELECTOR_MIN_MARGIN", 0.05):
            res_low = vectorDB.tally_consensus_votes(scores, self.weights)
        self.assertFalse(res_low.per_model["m3"]["abstained"])
        self.assertEqual(res_low.status, "selected")
        self.assertEqual(res_low.project_name, "A")


class TestInterfaceEarlyExit(unittest.TestCase):
    def _mock_llm(self, reply_text: str):
        mock_pipe = MagicMock(
            return_value=[{"generated_text": [{"role": "assistant", "content": reply_text}]}]
        )
        return mock_pipe

    def test_tie_skips_chunk_retrieval_and_sends_clarification_message(self):
        tie_result = vectorDB.ProjectSelectionResult(
            status="tie",
            project_name=None,
            project_db_path=None,
            candidates=["Multi-Cloud-Storage", "Project-Questions"],
            votes={"Multi-Cloud-Storage": 1.0, "Project-Questions": 1.0},
            total_votes_cast=2.0,
            panel_size=3,
            per_model={},
        )
        mock_pipe = self._mock_llm("Which project do you mean?")

        with (
            patch.object(vectorizer, "get_selector_model_names", return_value=["m1", "m2", "m3"]),
            patch.object(vectorizer, "encode_query_multi", return_value={"m1": [1.0], "m2": [1.0], "m3": [1.0]}),
            patch.object(vectorDB, "select_project_consensus", return_value=tie_result),
            patch.object(vectorDB, "select_project_chunks") as mock_chunks,
            patch.object(interface, "get_llm", return_value=mock_pipe),
        ):
            answer = interface.runQuery("How are chunks stored?")

        self.assertEqual(answer, "Which project do you mean?")
        mock_chunks.assert_not_called()
        mock_pipe.assert_called_once()
        sent_messages = mock_pipe.call_args[0][0]
        self.assertEqual(sent_messages[0]["content"], constants.NO_CONSENSUS_SYSTEM_PROMPT)
        self.assertIn("tie", sent_messages[1]["content"].lower())
        self.assertIn("Multi-Cloud-Storage", sent_messages[1]["content"])
        self.assertIn("Project-Questions", sent_messages[1]["content"])

    def test_all_abstained_skips_chunk_retrieval_and_lists_projects(self):
        abstain_result = vectorDB.ProjectSelectionResult(
            status="all_abstained",
            project_name=None,
            project_db_path=None,
            candidates=["Local_LLM", "Project-Questions"],
            votes={},
            total_votes_cast=0.0,
            panel_size=3,
            per_model={},
        )
        mock_pipe = self._mock_llm("Please specify a project.")

        with (
            patch.object(vectorizer, "get_selector_model_names", return_value=["m1", "m2", "m3"]),
            patch.object(vectorizer, "encode_query_multi", return_value={"m1": [1.0], "m2": [1.0], "m3": [1.0]}),
            patch.object(vectorDB, "select_project_consensus", return_value=abstain_result),
            patch.object(vectorDB, "select_project_chunks") as mock_chunks,
            patch.object(interface, "get_llm", return_value=mock_pipe),
        ):
            answer = interface.runQuery("hello")

        self.assertEqual(answer, "Please specify a project.")
        mock_chunks.assert_not_called()
        mock_pipe.assert_called_once()
        sent_messages = mock_pipe.call_args[0][0]
        self.assertEqual(sent_messages[0]["content"], constants.NO_CONSENSUS_SYSTEM_PROMPT)
        self.assertIn("Local_LLM", sent_messages[1]["content"])
        self.assertIn("Project-Questions", sent_messages[1]["content"])

    def test_selected_reuses_chunk_model_embedding(self):
        selected_result = vectorDB.ProjectSelectionResult(
            status="selected",
            project_name="Project-Questions",
            project_db_path="/fake/VectorDB.txt",
            candidates=["Project-Questions"],
            votes={"Project-Questions": 3.0},
            total_votes_cast=3.0,
            panel_size=3,
            per_model={},
        )
        mock_pipe = self._mock_llm("Here is the answer.")

        with (
            patch.object(vectorizer, "get_default_model_name", return_value="m1"),
            patch.object(vectorizer, "get_selector_model_names", return_value=["m1", "m2", "m3"]),
            patch.object(
                vectorizer,
                "encode_query_multi",
                return_value={"m1": [0.42], "m2": [0.1], "m3": [0.2]},
            ),
            patch.object(vectorizer, "encode_query") as mock_single_encode,
            patch.object(vectorDB, "select_project_consensus", return_value=selected_result),
            patch.object(
                vectorDB,
                "select_project_chunks",
                return_value=[(0.9, {"source": "a.py", "offset": 0, "size": 5})],
            ) as mock_chunks,
            patch.object(chunking, "read_chunk", return_value="print"),
            patch.object(interface, "get_llm", return_value=mock_pipe),
        ):
            answer = interface.runQuery("How does it work?")

        self.assertEqual(answer, "Here is the answer.")
        mock_single_encode.assert_not_called()
        mock_chunks.assert_called_once_with([0.42], "/fake/VectorDB.txt")
        sent_messages = mock_pipe.call_args[0][0]
        self.assertEqual(sent_messages[0]["content"], constants.SYSTEM_PROMPT)


class TestMultiModelSummarySync(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.projects_root = os.path.join(self.temp_dir.name, "Projects")
        self.storage_root = os.path.join(self.temp_dir.name, "Storage")
        self.projectdb_dir = os.path.join(self.storage_root, "Projects")
        self.summary_db_dir = os.path.join(self.storage_root, "project_summary_dbs")
        os.makedirs(self.projects_root)
        os.makedirs(self.projectdb_dir)

        self.const_patch = patch.multiple(
            constants,
            PROJECT_DIR=self.projects_root,
            PROJECTDB_DIRECTORY=self.projectdb_dir,
            VECTORDB_PATH="VectorDB.txt",
            PROJECT_SUMMARY_DB_DIR=self.summary_db_dir,
            VECTORIZER_MODEL_NAME="org/m1",
            PROJECT_SELECTOR_MODELS=["org/m1", "org/m2"],
            PROJECT_SELECTOR_MIN_MARGIN=0.1,
        )
        self.const_patch.start()

    def tearDown(self):
        self.const_patch.stop()
        self.temp_dir.cleanup()

    def _write(self, rel_path: str, content: str) -> str:
        full_path = os.path.join(self.projects_root, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        return full_path

    def _read_jsonl(self, path: str) -> list[dict]:
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_backfill_new_selector_model_creates_separate_file_without_reembedding_chunks(self):
        self._write("Alpha/README.md", "# Alpha\nAlpha project")
        self._write("Alpha/main.py", "print('alpha')\n")

        calls: list[tuple[str | None, str]] = []

        def fake_encode_doc(doc: str, model_name: str | None = None) -> list[float]:
            calls.append((model_name, doc))
            return [float(len(doc)), 1.0]

        with patch.object(vectorizer, "encode_document", side_effect=fake_encode_doc):
            # Initial sync: 2 summary embeddings (org/m1, org/m2) + 2 file chunks (README.md, main.py)
            chunking.run_discovery_update()
            self.assertEqual(len(calls), 4)
            self.assertTrue(os.path.isfile(vectorDB.get_model_summary_db_path("org/m1")))
            self.assertTrue(os.path.isfile(vectorDB.get_model_summary_db_path("org/m2")))
            self.assertTrue(vectorDB.has_project_readme("Alpha", "org/m1"))
            self.assertTrue(vectorDB.has_project_readme("Alpha", "org/m2"))

            # Verify standard single-embedding JSONL schema in each per-model file
            m1_entries = self._read_jsonl(vectorDB.get_model_summary_db_path("org/m1"))
            self.assertEqual(len(m1_entries), 1)
            self.assertIn("embedding", m1_entries[0])
            self.assertEqual(m1_entries[0]["metadata"]["project_name"], "Alpha")

            # Add org/m3 to PROJECT_SELECTOR_MODELS without modifying any files
            calls.clear()
            with patch.object(
                constants, "PROJECT_SELECTOR_MODELS", ["org/m1", "org/m2", "org/m3"]
            ):
                chunking.run_discovery_update()

            # Only org/m3 summary file should have been created & embedded
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "org/m3")
            self.assertTrue(os.path.isfile(vectorDB.get_model_summary_db_path("org/m3")))
            self.assertTrue(vectorDB.has_project_readme("Alpha", "org/m3"))

    def test_select_project_consensus_and_delete_across_per_model_files(self):
        self._write("Alpha/README.md", "# Alpha\nVector search")
        self._write("Beta/README.md", "# Beta\nCloud storage")

        def fake_encode_doc(doc: str, model_name: str | None = None) -> list[float]:
            return [1.0, 0.0] if "Alpha" in doc else [0.0, 1.0]

        with patch.object(vectorizer, "encode_document", side_effect=fake_encode_doc):
            chunking.run_discovery_update()

        with patch.object(
            vectorizer,
            "encode_query",
            side_effect=lambda q, model_name=None: [1.0, 0.0],
        ):
            res = vectorDB.select_project_consensus("vector search")

        self.assertEqual(res.status, "selected")
        self.assertEqual(res.project_name, "Alpha")
        self.assertEqual(res.project_db_path, vectorDB.get_project_db_path("Alpha"))

        # Deleting Alpha removes it from every per-model summary file
        vectorDB.delete_project_database("Alpha")
        self.assertFalse(vectorDB.has_project_readme("Alpha", "org/m1"))
        self.assertFalse(vectorDB.has_project_readme("Alpha", "org/m2"))
        self.assertTrue(vectorDB.has_project_readme("Beta", "org/m1"))
        self.assertTrue(vectorDB.has_project_readme("Beta", "org/m2"))


if __name__ == "__main__":
    unittest.main()
