import hashlib

from meta_harness.runners.api_inference import ApiInferenceRunner


def run_answers(root, answers):
    root.mkdir()
    candidate = root / "candidate.py"
    candidate.write_text("CANDIDATE_METHOD = 'candidate'\ndef candidate_prompt(example, baseline_prompt):\n    return baseline_prompt\n")
    runner = ApiInferenceRunner({
        "task_protocol": "generative_qa", "candidate_hook": "candidate_prompt",
        "dataset": {"repository_id": "org/data", "revision": "main", "split": "test",
                    "field_mapping": {"prompt": "question", "target": "answer"}},
        "model": {"repository_id": "org/model", "revision": "main", "task": "causal_lm"},
        "metric": {"name": "exact_match", "direction": "higher"},
        "seeds": [0], "dependencies": ["httpx"],
        "artifact_contract": ["final_results"], "preferred_backends": ["cpu"],
    }, candidate_adapter_path=candidate, output_dir=root / "results")
    runner.prepare()
    runner.provider_name = "provider"
    responses = iter(answers)
    runner._call = lambda *args, **kwargs: (next(responses), 1, {"model": "served"})
    for _ in answers:
        runner._one_call("prompt")
    return runner._gpu_environment()["inference"]


def test_different_response_boundaries_have_different_digests(tmp_path):
    left = run_answers(tmp_path / "left", ["ab", "c"])
    right = run_answers(tmp_path / "right", ["a", "bc"])
    assert left["calls"] == right["calls"] == 2
    assert left["response_digest_sha256"] != right["response_digest_sha256"]


def test_digest_format_is_versioned_and_uses_utf8_byte_lengths(tmp_path):
    answers = ["中文", "é🙂"]
    result = run_answers(tmp_path / "run", answers)
    framed = b"".join(len(text.encode("utf-8")).to_bytes(8, "big") + text.encode("utf-8") for text in answers)
    assert result["response_digest_sha256"] == hashlib.sha256(framed).hexdigest()
    assert result["response_digest_format"] == "utf8_length_prefixed_v1"
    assert result["served_model_ids"] == ["served"]
