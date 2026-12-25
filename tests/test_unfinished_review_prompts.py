"""All reviewers receive the same draft assumptions, including on host resumes."""

from collections import Counter
from types import SimpleNamespace

import pytest

from p_accept.dossier import TechnicalDossier, extract_dossier
from p_accept.evaluators import HostSubagentOfflineEvaluator, SubagentTasksPending, create_evaluator
from p_accept.evaluators.base import CheckpointStore, UNFINISHED_REVIEW_NOTICE
from p_accept.ranking import DIMENSIONS_V2, run_comparative_ranking, run_direct_pairwise_verification
from p_accept.rubric import V41_PROMPT_VERSION


def test_all_host_waves_use_the_same_notice_and_separate_keys(tmp_path):
    ev = HostSubagentOfflineEvaluator()
    store = CheckpointStore(tmp_path / "eval.jsonl")
    kwargs = dict(prompt_version=V41_PROMPT_VERSION, checkpoint=store)

    def collect_tasks(unfinished):
        # Keep all other task content identical across modes, including XX.
        ev.unfinished = unfinished
        extract_dossier("one", "Accuracy XX%", ev, **kwargs)
        tasks = ev.consume_pending_tasks()
        papers = [TechnicalDossier(key, ev.model, {"prompt_version": V41_PROMPT_VERSION})
                  for key in ("one", "two")]
        with pytest.raises(SubagentTasksPending) as pending:
            run_comparative_ranking(papers[0], papers[1:], ev, n_permutations=1, **kwargs)
        tasks.extend(pending.value.tasks)
        assert {t["record_template"]["dim"] for t in pending.value.tasks} == set(DIMENSIONS_V2)

        for stage, response in [
            ("stage_c_prosecutor", {"charges": []}),
            ("stage_c_defender", {"resolutions": []}),
            ("stage_c", None),
        ]:
            with pytest.raises(SubagentTasksPending) as pending:
                run_direct_pairwise_verification(
                    "one", "Accuracy XX%", [("two", "Precision XX%")], ev,
                    isolated_v41_arbitration=True, bidirectional=True, **kwargs,
                )
            tasks.extend(pending.value.tasks)
            for task in pending.value.tasks:
                assert task["stage"] == stage
                if response:
                    store.put(task["cache_key"], {"parsed": response})

        assert Counter(t["stage"] for t in tasks) == {
            "stage_a_v41": 1, "stage_b": 6, "stage_c_prosecutor": 2,
            "stage_c_defender": 2, "stage_c": 2,
        }
        return tasks

    finished, draft = collect_tasks(False), collect_tasks(True)
    assert {t["cache_key"] for t in finished}.isdisjoint(t["cache_key"] for t in draft)
    for normal, pending in zip(finished, draft):
        assert normal["user_prompt"] == pending["user_prompt"]
        assert UNFINISHED_REVIEW_NOTICE not in normal["system_prompt"]
        assert pending["system_prompt"] == UNFINISHED_REVIEW_NOTICE + "\n\n" + normal["system_prompt"]


@pytest.mark.parametrize("spec", ["claude:opus-5.6", "codex:gpt-6.3-astra"])
def test_cli_reviewers_receive_notice_even_on_schema_retry(spec, monkeypatch):
    prompts = []

    def fake_run(cmd, **kwargs):
        if cmd[0] == "claude":
            prompts.append(cmd[cmd.index("--system-prompt") + 1])
        else:
            prompts.append(kwargs["input"].split("USER TASK:")[0])
        return SimpleNamespace(returncode=0, stdout="{}")

    monkeypatch.setattr("p_accept.evaluators.cli_adapters.subprocess.run", fake_run)
    ev = create_evaluator(spec)
    ev.unfinished = True
    with pytest.raises(ValueError, match="failed schema validation"):
        extract_dossier("one", "Accuracy XX%", ev, prompt_version=V41_PROMPT_VERSION)
    assert len(prompts) == 2
    for prompt in prompts:
        assert prompt.count("All manuscripts in this comparison are unfinished") == 1
        assert "XX" in prompt and "conditional hypotheses" in prompt
        assert "Never infer, reconstruct or invent" in prompt
        assert "method schematics only" in prompt
