"""Offline checks for DeepEval integration and eval-compatible output."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from agentic_rag.chunking import Chunk
from eval.gen_golden_set_from_context import (
    build_synthesizer,
    generate_golden,
    group_contexts,
    main,
)
from eval.run_eval import load_golden


def golden(question="What is the capital of France?", output="- France's capital is Paris.",
           context=None):
    return SimpleNamespace(input=question, expected_output=output,
                           context=context or ["Paris is the capital of France."])


def test_synthesizer_configuration(monkeypatch):
    constructor = Mock()
    config = SimpleNamespace(FiltrationConfig=Mock(side_effect=lambda **kw: kw),
                             EvolutionConfig=Mock(side_effect=lambda **kw: kw),
                             StylingConfig=Mock(side_effect=lambda **kw: kw))
    evolution = SimpleNamespace(CONCRETIZING="concretizing", CONSTRAINED="constrained",
                                MULTICONTEXT="multicontext")
    monkeypatch.setitem(sys.modules, "deepeval", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deepeval.synthesizer", SimpleNamespace(Synthesizer=constructor))
    monkeypatch.setitem(sys.modules, "deepeval.synthesizer.config", config)
    monkeypatch.setitem(sys.modules, "deepeval.synthesizer.types", SimpleNamespace(Evolution=evolution))
    build_synthesizer("test-model")
    kwargs = constructor.call_args.kwargs
    assert kwargs["filtration_config"] == {
        "critic_model": "gpt-6-luna", "synthetic_input_quality_threshold": 0.5,
    }
    assert kwargs["evolution_config"] == {
        "evolutions": {"concretizing": 0.4, "constrained": 0.4, "multicontext": 0.2},
        "num_evolutions": 1,
    }
    assert all(kwargs["styling_config"][field] for field in (
        "scenario", "task", "input_format", "expected_output_format",
    ))


def test_generated_records_load_in_eval_runner(tmp_path):
    chunk = Chunk("sample_c00", "Paris is the capital of France.", "sample.md")
    synthesizer = Mock()
    synthesizer.generate_goldens_from_contexts.return_value = [golden()]
    records = generate_golden([chunk], 1, synthesizer)
    synthesizer.generate_goldens_from_contexts.assert_called_once_with(
        contexts=[[chunk.text]], source_files=["sample.md"],
        include_expected_output=True, max_goldens_per_context=2,
    )
    path = tmp_path / "golden.yaml"
    path.write_text(yaml.safe_dump(records), encoding="utf-8")
    loaded = load_golden(path)
    assert loaded[0]["expected_facts"] == ["France's capital is Paris."]
    assert loaded[0]["chunk_ids"] == ["sample_c00"]
    assert loaded[0]["id"] == "c001"


def test_neighboring_chunks_grouped_within_source():
    chunks = [Chunk(str(i), f"Text {i}", source) for i, source in enumerate(
        ["a.md", "a.md", "a.md", "b.md", "b.md"]
    )]
    assert [[chunk.id for chunk in group] for group in group_contexts(chunks)] == [
        ["0", "1"], ["2"], ["3", "4"],
    ]


def test_reordered_goldens_keep_correct_provenance():
    chunks = [Chunk("a", "Text A", "a.md"), Chunk("b", "Text B", "b.md")]
    synthesizer = Mock()
    synthesizer.generate_goldens_from_contexts.return_value = [
        golden("Question B?", "- Fact B\n- Another fact", ["Text B"]),
        golden("Question A?", "- Fact A", ["Text A"]),
    ]
    records = generate_golden(chunks, 4, synthesizer)
    assert records[0]["source"] == "b.md"
    assert records[0]["expected_facts"] == ["Fact B", "Another fact"]
    assert records[1]["source"] == "a.md"


@pytest.mark.parametrize("output", [None, "", " "])
def test_missing_expected_output_is_rejected(output):
    synthesizer = Mock()
    synthesizer.generate_goldens_from_contexts.return_value = [golden(output=output)]
    with pytest.raises(ValueError, match="expected_output"):
        generate_golden([Chunk("a", "Paris is the capital of France.", "a.md")], 1, synthesizer)


def test_count_cap_and_deduplication():
    chunk = Chunk("a", "Paris is the capital of France.", "a.md")
    synthesizer = Mock()
    synthesizer.generate_goldens_from_contexts.return_value = [
        golden(), golden(), golden("Another question?"), golden("Extra question?"),
    ]
    records = generate_golden([chunk], 2, synthesizer)
    assert len(records) == 2
    assert records[1]["question"] == "Another question?"


def test_existing_output_is_preserved(tmp_path):
    path = tmp_path / "golden.yaml"
    path.write_text("existing", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--output", str(path)])
    assert path.read_text(encoding="utf-8") == "existing"


def test_missing_context_does_not_write_output(tmp_path):
    output = tmp_path / "golden.yaml"
    assert main(["--context", str(tmp_path / "missing"), "--output", str(output)]) == 1
    assert not output.exists()
