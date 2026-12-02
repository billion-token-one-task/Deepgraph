import sys
from types import SimpleNamespace
from unittest import mock

from agents import dataset_resolver


def probe(*, features=None, builder_error=None, splits=("test",), config_error=None):
    datasets = SimpleNamespace(
        get_dataset_config_names=mock.Mock(return_value=["main"], side_effect=config_error),
        get_dataset_split_names=mock.Mock(return_value=list(splits)),
        load_dataset_builder=mock.Mock(
            return_value=SimpleNamespace(info=SimpleNamespace(features=features)),
            side_effect=builder_error,
        ),
    )
    recipe = {
        "hf_dataset": "example/qa", "config": "main", "split": "test",
        "question_field": "question", "answer_field": "answer",
        "resolved": True, "metadata_verified": True,
    }
    with mock.patch.dict(sys.modules, {"datasets": datasets}), mock.patch.multiple(
        dataset_resolver, DATASET_RESOLVER_ENABLED=True,
        DATASET_RESOLVER_ALLOW_NETWORK=True, DATASET_RESOLVER_METADATA_PROBE_ENABLED=True,
    ):
        return dataset_resolver.refine_recipe_with_hf_metadata(recipe)


def test_failed_feature_probe_cannot_report_verified_metadata():
    result = probe(builder_error=RuntimeError("builder metadata unavailable"))
    assert result["metadata_verified"] is False
    assert result["metadata_probe"]["status"] == "failed"
    assert result["metadata_probe"]["stage"] == "features"
    assert "builder metadata unavailable" in result["metadata_probe"]["error"]
    assert result["resolved"] is True


def test_missing_answer_column_does_not_verify_a_guessed_recipe():
    result = probe(features={"question": object(), "unrelated": object()})
    assert result["metadata_verified"] is False
    assert result["metadata_probe"]["stage"] == "features"
    assert "answer_field" in result["metadata_probe"]["missing_fields"]


def test_absent_features_do_not_verify_a_guessed_recipe():
    result = probe()
    assert result["metadata_verified"] is False
    assert result["metadata_probe"]["missing_fields"] == ["question_field", "answer_field"]


def test_no_available_splits_does_not_verify_the_requested_split():
    result = probe(features={"question": object(), "answer": object()}, splits=())
    assert result["metadata_verified"] is False
    assert result["metadata_probe"]["stage"] == "splits"


def test_failed_reprobe_clears_stale_verification():
    result = probe(config_error=RuntimeError("config metadata unavailable"))
    assert result["metadata_verified"] is False
    assert result["metadata_probe"]["stage"] == "configs"


def test_available_columns_and_split_are_verified_and_refined():
    result = probe(features={"question_stem": object(), "answerKey": object()})
    assert result["metadata_verified"] is True
    assert result["metadata_probe"]["status"] == "ok"
    assert result["question_field"] == "question_stem"
    assert result["answer_field"] == "answerKey"
    assert result["split"] == "test"
