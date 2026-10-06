"""kaggle/labels_llm.py: the language-model report reader.

The model itself cannot run here (no GPU, no 16 GB download), so the tests
replace it with a stand-in that returns the kinds of replies real models
produce: clean JSON, JSON in ``` fences, a thinking block first, synonyms,
missing keys, and garbage. Everything around the model - parsing, the label
format, resuming, and the scoring against expert labels - is exercised.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "kaggle" / "labels_llm.py"


@pytest.fixture(scope="module")
def llm():
    source = SCRIPT.read_text().split("# RUN\n")[0]
    namespace: dict = {}
    exec(compile(source, str(SCRIPT), "exec"), namespace)
    return SimpleNamespace(**namespace)


def answer(llm, **overrides):
    reply = {"language": "english", **{f: "not_mentioned" for f in llm.FIELDS}}
    reply.update(overrides)
    return json.dumps(reply)


def test_prompt_names_every_field_and_warns_about_the_indication(llm):
    system, user = llm.build_messages("Findings: small joint effusion.")
    for field in llm.FIELDS:
        assert field in system["content"]
    assert "indication" in system["content"].lower()
    assert "small joint effusion" in user["content"]


def test_parses_clean_json(llm):
    parsed = llm.parse_output(answer(llm, ACL="present", Effusion="uncertain"))
    assert parsed["ACL"] == "present" and parsed["Effusion"] == "uncertain"
    assert parsed["MCL"] == "not_mentioned" and parsed["language"] == "english"


def test_parses_fenced_json_after_a_thinking_block(llm):
    reply = "<think>the ACL is torn</think>\n```json\n" + answer(llm, ACL="present") + "\n```"
    assert llm.parse_output(reply)["ACL"] == "present"


def test_accepts_synonyms_and_case(llm):
    reply = answer(llm, ACL="Yes", MCL="Not mentioned", Effusion="NO", Synovitis="possible")
    parsed = llm.parse_output(reply)
    assert (parsed["ACL"], parsed["MCL"], parsed["Effusion"], parsed["Synovitis"]) == \
        ("present", "not_mentioned", "absent", "uncertain")


def test_bakers_key_without_apostrophe_is_understood(llm):
    reply = json.loads(answer(llm))
    del reply["Baker's"]
    reply["Bakers"] = "present"
    assert llm.parse_output(json.dumps(reply))["Baker's"] == "present"


@pytest.mark.parametrize("reply", ["", "The ACL is torn.", "{not json}", '{"ACL": "present"}', "[1, 2]"])
def test_unreadable_replies_are_failures_not_guesses(llm, reply):
    assert llm.parse_output(reply) is None


def test_label_rows_use_the_rule_reader_format(llm):
    row = llm.to_row("1.2", llm.parse_output(answer(llm, ACL="present", MCL="uncertain",
                                                     Effusion="absent")))
    assert (row["ACL"], row["ACL__basis"]) == (1, "asserted")
    assert (row["MCL"], row["MCL__basis"]) == (1, "hedged")
    assert (row["Effusion"], row["Effusion__basis"]) == (0, "denied")
    assert (row["Fracture"], row["Fracture__basis"]) == (0, "absent")
    failed = llm.to_row("1.3", None)
    assert failed["ACL__basis"] == "no_text" and np.isnan(failed["ACL"])
    assert failed["llm_status"] == "failed"


def test_training_understands_every_basis_the_llm_writes(llm):
    source = (SCRIPT.parent / "train_image_model.py").read_text()
    for basis in set(llm.BASIS.values()) | {"no_text"}:
        assert f'"{basis}"' in source


def test_auc_counts_ties_as_half(llm):
    assert llm.auc([1, 0], [1.0, 0.0]) == 1.0
    assert llm.auc([1, 0], [0.0, 1.0]) == 0.0
    assert llm.auc([1, 0], [0.5, 0.5]) == 0.5
    assert np.isnan(llm.auc([1, 1], [0.2, 0.9]))


def test_f1_counts_nothing_found_as_zero(llm):
    assert llm.f1([1, 1, 0], [0, 0, 0]) == 0.0
    assert llm.f1([1, 0], [1, 0]) == 1.0


def test_labelling_loop_resumes_and_logs(llm, tmp_path):
    frame = pd.DataFrame({"StudyInstanceUID": ["a", "b", "c"],
                          "Report": ["ACL torn.", "Normal knee.", "Small effusion."]})
    calls = []

    def fake_generate(message_lists):
        calls.append(len(message_lists))
        return [answer(llm, ACL="present") if "torn" in m[1]["content"] else "garbage"
                for m in message_lists]

    log = tmp_path / "llm_raw.jsonl"
    done = llm.label_frame(frame, fake_generate, {"b": {"StudyInstanceUID": "b", "parsed": None}},
                           log, batch=2, progress=lambda *_: None)
    assert sum(calls) == 2                      # "b" was already done
    assert done["a"]["parsed"]["ACL"] == "present"
    assert done["c"]["parsed"] is None          # garbage is a recorded failure
    assert len(log.read_text().splitlines()) == 2
    assert all(json.loads(line)["reader"] == llm.READER for line in log.read_text().splitlines())


# ---------------------------------------------------------------------------
# v7: graded answers, a reader tag on every answer, and the verdict against v6
# ---------------------------------------------------------------------------
def test_graded_answers_keep_the_status_and_record_the_grade(llm):
    parsed = llm.parse_output(answer(llm, Effusion="present_minor", ACL="present_major",
                                     MCL="Present (minor)", Fracture="present", Synovitis="uncertain"))
    assert [parsed[f] for f in ("Effusion", "ACL", "MCL", "Fracture", "Synovitis")] == \
        ["present", "present", "present", "present", "uncertain"]
    assert parsed["grade"]["Effusion"] == "minor" and parsed["grade"]["MCL"] == "minor"
    assert parsed["grade"]["ACL"] == "major"
    assert parsed["grade"]["Fracture"] == "" and parsed["grade"]["Synovitis"] == ""
    row = llm.to_row("1.2", parsed)
    assert (row["Effusion"], row["Effusion__basis"], row["Effusion__grade"]) == (1, "asserted", "minor")
    assert row["ACL__grade"] == "major" and row["Synovitis__grade"] == ""
    assert row["llm_reader"] == llm.READER


def test_the_prompt_offers_both_grades(llm):
    system, _ = llm.build_messages("x")
    assert "present_major" in system["content"] and "present_minor" in system["content"]
    assert '"present"' not in system["content"]    # the JSON template asks for graded statuses


def test_grades_break_ties_that_v6_could_not(llm):
    # Two asserted effusions, one small and one large: the basis score ties them,
    # the graded score puts the large one first. Hedged stays below both.
    frame = pd.DataFrame({"Effusion__basis": ["asserted", "asserted", "hedged", "denied"],
                          "Effusion__grade": ["minor", "major", "", ""]})
    plain = frame["Effusion__basis"].map(llm.BASIS_SCORE).tolist()
    graded = llm.graded_scores(frame, "Effusion").tolist()
    assert plain[0] == plain[1]
    assert graded[1] > graded[0] > graded[2] > graded[3]
    truth = [0, 1, 0, 0]
    assert llm.auc(truth, graded) > llm.auc(truth, plain)


def test_graded_scores_fall_back_to_the_basis_without_a_grade_column(llm):
    frame = pd.DataFrame({"ACL__basis": ["asserted", "hedged", "absent"]})
    assert llm.graded_scores(frame, "ACL").tolist() == [1.0, 0.6, 0.25]


def test_paired_gain_is_zero_for_identical_readers_and_fails_the_rule(llm):
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 2, (58, 12)).astype(float)
    scores = rng.random((58, 12))
    gain, low, high, _ = llm.paired_gain(truth, scores, scores, n_boot=200)
    assert gain == 0.0 and low == 0.0 and high == 0.0
    assert llm.verdict(gain, low, 0.02) == "FAIL"


def test_paired_gain_passes_a_clearly_better_reader(llm):
    rng = np.random.default_rng(2)
    truth = rng.integers(0, 2, (58, 12)).astype(float)
    noisy = truth + rng.normal(0, 0.9, truth.shape)       # a weak reader
    clean = truth + rng.normal(0, 0.2, truth.shape)       # a strong one
    gain, low, _, wins = llm.paired_gain(truth, clean, noisy, n_boot=300)
    assert gain > 0.1 and low > 0 and wins > 0.95
    assert llm.verdict(gain, low, 0.02) == "PASS"
    assert llm.verdict(0.019, 0.001, 0.02) == "FAIL"      # a gain below the margin never passes
    assert llm.verdict(0.05, -0.001, 0.02) == "FAIL"      # nor one whose interval reaches zero


def test_resume_takes_only_this_readers_answers(llm, tmp_path):
    # Attaching v6's output (for the comparison) must not make v7 skip reports:
    # v6's file has another name, and a v7 file from another model is ignored too.
    llm.find_files.__globals__["INPUT_ROOT"] = tmp_path
    llm.load_done.__globals__["WORKING"] = tmp_path / "working"
    (tmp_path / "v6").mkdir()
    (tmp_path / "v6" / "llm_raw.jsonl").write_text(json.dumps({"StudyInstanceUID": "a", "parsed": None}) + "\n")
    (tmp_path / "v7").mkdir()
    (tmp_path / "v7" / llm.RAW).write_text(
        json.dumps({"StudyInstanceUID": "b", "parsed": None, "reader": llm.READER}) + "\n"
        + json.dumps({"StudyInstanceUID": "c", "parsed": None, "reader": "Qwen/Qwen3-8B 16-bit prompt v7-graded"}) + "\n")
    assert set(llm.load_done()) == {"b"}


def test_a_local_copy_of_another_model_is_not_used(llm, tmp_path):
    llm.find_files.__globals__["INPUT_ROOT"] = tmp_path
    for folder in ("qwen3-8b/transformers/default/1", "qwen3-14b/transformers/default/1"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "config.json").write_text("{}")
    found = llm.local_model_dirs("Qwen/Qwen3-14B")
    assert [p.relative_to(tmp_path).parts[0] for p in found] == ["qwen3-14b"]
    assert llm.local_model_dirs("Qwen/Qwen3-32B") == []


def test_other_label_files_are_found_but_competition_files_are_not(llm, tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "INPUT_ROOT", tmp_path, raising=False)
    llm.find_files.__globals__["INPUT_ROOT"] = tmp_path
    (tmp_path / "public").mkdir()
    pd.DataFrame({"StudyInstanceUID": ["a"], **{f: [1] for f in llm.LABELS}}).to_csv(
        tmp_path / "public" / "llm_labels.csv", index=False)
    pd.DataFrame({"StudyInstanceUID": ["a"], **{f: [1] for f in llm.LABELS}}).to_csv(
        tmp_path / "public" / "train.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "public" / "other.csv", index=False)
    (tmp_path / "baseline").mkdir()
    pd.DataFrame({"StudyInstanceUID": ["t"], **{f: [0.5] for f in llm.LABELS}}).to_csv(
        tmp_path / "baseline" / "submission.csv", index=False)
    found = llm.label_sources(exclude=set())
    assert list(found) == ["public/llm_labels.csv"]


@pytest.mark.parametrize("gold_only", [True, False])
def test_whole_run_on_a_synthetic_mount(tmp_path, capsys, gold_only):
    """The RUN section itself, with the model replaced by a stand-in.

    gold_only=True is the trial; False is v8's default, the full run for G1.
    """
    inputs, working = tmp_path / "input", tmp_path / "working"
    comp = inputs / "competitions" / "rsna"
    comp.mkdir(parents=True)
    working.mkdir()
    labels = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
              "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
    rows = []
    for i in range(6):
        gold = {f: float(i % 2) for f in labels} if i < 4 else {f: np.nan for f in labels}
        rows.append({"StudyInstanceUID": f"s{i}", "Report": "ACL torn." if i % 2 else "Normal.",
                     **gold})
    pd.DataFrame(rows).to_csv(comp / "train.csv", index=False)
    pd.DataFrame({"StudyInstanceUID": ["s0"]}).to_csv(comp / "train_series.csv", index=False)
    rule = inputs / "labels-from-reports"
    rule.mkdir()
    pd.DataFrame([{"StudyInstanceUID": f"s{i}",
                   **{f: i % 2 for f in labels},
                   **{f"{f}__basis": "asserted" if i % 2 else "denied" for f in labels}}
                  for i in range(6)]).to_csv(rule / "labels_from_reports.csv", index=False)
    # v6's output, attached for the verdict: a reader that got every study backwards,
    # with its raw answers beside it (which v7 must not resume from).
    v6 = inputs / "labels-llm"
    v6.mkdir()
    pd.DataFrame([{"StudyInstanceUID": f"s{i}",
                   **{f: 1 - i % 2 for f in labels},
                   **{f"{f}__basis": "denied" if i % 2 else "asserted" for f in labels}}
                  for i in range(6)]).to_csv(v6 / "labels_llm.csv", index=False)
    (v6 / "llm_raw.jsonl").write_text("".join(
        json.dumps({"StudyInstanceUID": f"s{i}", "parsed": None}) + "\n" for i in range(6)))

    import os
    os.environ["KNEE_INPUT_ROOT"], os.environ["KNEE_WORKING"] = str(inputs), str(working)
    try:
        source = SCRIPT.read_text()
        assert "GOLD_ONLY = False " in source                 # v8: the full run is the default
        source = source.replace("GOLD_ONLY = False ", f"GOLD_ONLY = {gold_only} ")
        top, run = source.split("# RUN\n")
        namespace: dict = {}
        exec(compile(top, str(SCRIPT), "exec"), namespace)

        def fake_load_model(_model_id):
            def generate(message_lists):
                out = []
                for m in message_lists:
                    torn = "torn" in m[1]["content"]
                    out.append(json.dumps({"language": "english",
                                           **{f: ("present_major" if torn else "absent")
                                              for f in namespace["FIELDS"]}}))
                return out
            return generate

        namespace["load_model"] = fake_load_model
        exec(compile("# RUN\n" + run, str(SCRIPT), "exec"), namespace)
    finally:
        del os.environ["KNEE_INPUT_ROOT"], os.environ["KNEE_WORKING"]

    printed = capsys.readouterr().out
    saved = pd.read_csv(working / "labels_llm2.csv")
    assert not (working / "labels_llm.csv").exists()     # v6's file name is never overwritten
    assert len(saved) == (4 if gold_only else 6)         # GOLD_ONLY: the 4 labelled studies
    if gold_only:
        assert "Do NOT start the full run" in printed
    else:
        assert "All 4,407 read" in printed and "Do NOT start the full run" not in printed
    assert (saved["llm_status"] == "ok").all()           # read afresh, not resumed from v6's answers
    assert set(saved["ACL__grade"].fillna("")) == {"major", ""}
    assert "LABEL QUALITY ON THE 4 EXPERT-LABELLED STUDIES" in printed
    assert "source A: labels-from-reports/labels_from_reports.csv  (our rule reader)" in printed
    assert "labels-llm/labels_llm.csv  (v6: the labels we train on now)" in printed
    assert "PAIRED COMPARISON WITH v6" in printed and "VERDICT: PASS" in printed
    assert "ahead in 100% of redraws" in printed   # one-class redraws are dropped, not losses
    assert "speed:" in printed
    assert "HYPOTHESIS: meniscal degeneration" in printed
    assert "1.000" in printed                            # the stand-in reads these perfectly


def test_refuses_to_run_without_a_gpu(llm):
    # v1 fell back to the CPU without a word and took 1,448 s per report.
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    with pytest.raises(RuntimeError, match="No GPU"):
        llm.load_model("Qwen/Qwen3-8B")


def test_placement_check_names_cpu_and_disk(llm):
    source = SCRIPT.read_text()
    assert '"cpu" in placement or "disk" in placement' in source


class FakeOOM(Exception):
    pass


def test_out_of_memory_halves_the_batch_until_it_fits(llm):
    # v2 crashed on its second batch: longer reports need more memory.
    sizes = []

    def run(items):
        sizes.append(len(items))
        if len(items) > 4:
            raise FakeOOM()
        return [f"ok {i}" for i in items]

    messages = []
    out = llm.split_on_oom(run, list(range(16)), lambda e: isinstance(e, FakeOOM),
                           on_split=messages.append)
    assert out == [f"ok {i}" for i in range(16)]          # every report, in order
    # each half is tried whole before it is split again
    assert sizes == [16, 8, 4, 4, 8, 4, 4]
    assert len(messages) == 3


def test_other_errors_are_not_retried(llm):
    def fails(items):
        raise ValueError("not memory")
    with pytest.raises(ValueError):
        llm.split_on_oom(fails, [1, 2], lambda e: isinstance(e, FakeOOM))


def test_a_report_that_never_fits_is_recorded_not_fatal(llm):
    def always_oom(items):
        raise FakeOOM()
    out = llm.split_on_oom(always_oom, [1, 2, 3], lambda e: isinstance(e, FakeOOM),
                           on_split=lambda *_: None)
    assert out == [llm.UNREADABLE] * 3
    assert llm.parse_output(llm.UNREADABLE) is None


def test_retry_happens_after_the_failed_attempt_is_released(llm):
    # v5 retried inside the except block, which keeps the failed attempt (and
    # its GPU memory) alive. Each retry must start with no exception in flight,
    # and after cleanup has run.
    import sys
    events = []

    def run(items):
        events.append(("run", len(items), sys.exc_info()[0] is None))
        if len(items) > 1:
            raise FakeOOM()
        return ["ok"]

    llm.split_on_oom(run, [1, 2], lambda e: isinstance(e, FakeOOM),
                     on_split=lambda *_: None, cleanup=lambda: events.append(("cleanup",)))
    assert events[0] == ("run", 2, True)
    assert events[1] == ("cleanup",)
    assert all(e[2] for e in events if e[0] == "run")      # no exception in flight on any retry


def test_failed_attempt_is_garbage_before_the_retry(llm):
    # Stand-in for GPU tensors: an object created inside the failing attempt.
    # With v5's retry-inside-except it stayed alive; it must now be collectable.
    import gc
    import weakref

    class Activations:
        pass

    refs, alive_at_retry = [], []

    def run(items):
        if refs:
            alive_at_retry.append(refs[0]() is not None)
        big = Activations()
        refs.append(weakref.ref(big))
        if len(items) > 1:
            raise FakeOOM()
        return ["ok"] * len(items)

    llm.split_on_oom(run, [1, 2], lambda e: isinstance(e, FakeOOM),
                     on_split=lambda *_: None, cleanup=gc.collect)
    assert alive_at_retry and not any(alive_at_retry)


def test_old_retry_inside_except_would_fail_this_check():
    # The same check against v5's structure, to show the test can tell them apart.
    import gc
    import weakref

    class Activations:
        pass

    refs, alive_at_retry = [], []

    def run(items):
        if refs:
            alive_at_retry.append(refs[0]() is not None)
        big = Activations()
        refs.append(weakref.ref(big))
        if len(items) > 1:
            raise FakeOOM()
        return ["ok"]

    def old_split(items):
        try:
            return run(items)
        except FakeOOM:
            gc.collect()
            return old_split(items[:1]) + old_split(items[1:])

    old_split([1, 2])
    assert alive_at_retry[0] is True


def test_after_an_overflow_later_groups_start_at_the_size_that_fitted(llm):
    sizes, shrunk = [], []

    def run(items):
        if len(items) > 8:
            raise MemoryError
        sizes.append(len(items))
        return list(items)

    out = llm.split_on_oom(run, list(range(16)), lambda e: isinstance(e, MemoryError),
                           on_split=lambda *_: None, shrink=shrunk.append)
    assert out == list(range(16)) and sizes == [8, 8] and shrunk == [8]
    assert [len(g) for g in llm.capped_groups(list(range(16)), 8)] == [8, 8]
    assert [len(g) for g in llm.capped_groups(list(range(5)), None)] == [5]
    assert llm.capped_groups([], None) == []


def test_resume_names_the_file_it_resumed_from(llm, tmp_path):
    llm.find_files.__globals__["INPUT_ROOT"] = tmp_path
    llm.load_done.__globals__["WORKING"] = tmp_path / "working"
    (tmp_path / "earlier").mkdir()
    (tmp_path / "earlier" / llm.RAW).write_text(
        json.dumps({"StudyInstanceUID": "a", "parsed": None, "reader": llm.READER}) + "\n"
        + json.dumps({"StudyInstanceUID": "b", "parsed": None, "reader": "another"}) + "\n")
    said = []
    llm.load_done(report=said.append)
    assert said == [f"  resuming from {tmp_path / 'earlier' / llm.RAW}: 1 answers by this reader,"
                    " 1 by another reader ignored"]
