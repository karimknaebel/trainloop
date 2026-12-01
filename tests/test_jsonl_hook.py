import json
import logging
from types import SimpleNamespace

from trainloop import JSONLHook


def test_jsonl_hook_writes_interleaved_events_and_appends_on_resume(tmp_path):
    trainer = SimpleNamespace(workspace=tmp_path, step=10, logger=logging.getLogger())
    hook = JSONLHook()
    hook.on_before_train(trainer)
    hook.on_log_scalars(trainer, {"loss": {"train": 0.5}})
    hook.on_log_scalars(trainer, {"loss": {"val.Hypersim": float("nan")}}, dry_run=True)

    path = tmp_path / "metrics.jsonl"
    assert len(path.read_text().splitlines()) == 1
    hook.on_after_train(trainer)

    trainer.step = 20
    hook = JSONLHook()
    hook.on_before_train(trainer)
    hook.on_log_scalars(
        trainer,
        {
            "metric": {
                "rel": {"val.Hypersim": 0.1},
                "nan": {"val.Hypersim": float("nan")},
                "positive_inf": {"val.Hypersim": float("inf")},
                "negative_inf": {"val.Hypersim": -float("inf")},
                "missing": {"val.Hypersim": None},
            }
        },
    )
    hook.on_after_train(trainer)

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["step"] for event in events] == [10, 20]
    assert events[0]["data"] == {"loss": {"train": 0.5}}
    assert "non_finite" not in events[0]
    assert events[1]["data"] == {
        "metric": {
            "rel": {"val.Hypersim": 0.1},
            "nan": {"val.Hypersim": None},
            "positive_inf": {"val.Hypersim": None},
            "negative_inf": {"val.Hypersim": None},
            "missing": {"val.Hypersim": None},
        }
    }
    assert events[1]["non_finite"] == {
        "metric": {
            "nan": {"val.Hypersim": "NaN"},
            "positive_inf": {"val.Hypersim": "Infinity"},
            "negative_inf": {"val.Hypersim": "-Infinity"},
        }
    }
    assert all(isinstance(event["wall_time"], float) for event in events)


def test_jsonl_hook_creates_missing_parent_directories(tmp_path):
    trainer = SimpleNamespace(workspace=tmp_path / "run")
    hook = JSONLHook(filename="logs/metrics.jsonl")
    hook.on_before_train(trainer)
    hook.on_after_train(trainer)

    assert (trainer.workspace / "logs/metrics.jsonl").is_file()


def test_jsonl_hook_only_logs_during_training(tmp_path):
    trainer = SimpleNamespace(workspace=tmp_path / "run", step=0)
    hook = JSONLHook()
    hook.on_log_scalars(trainer, {"baseline": 1})
    assert not trainer.workspace.exists()

    hook.on_before_train(trainer)
    hook.on_log_scalars(trainer, {"loss": 0.5})
    hook.on_after_train(trainer)
    hook.on_log_scalars(trainer, {"final": 0.25})

    event = json.loads((trainer.workspace / "metrics.jsonl").read_text())
    assert event["data"] == {"loss": 0.5}


def test_jsonl_hook_only_opens_on_rank_zero(tmp_path, monkeypatch):
    monkeypatch.setattr("trainloop.hooks.dist.is_available", lambda: True)
    monkeypatch.setattr("trainloop.hooks.dist.is_initialized", lambda: True)
    monkeypatch.setattr("trainloop.hooks.dist.get_rank", lambda: 1)

    hook = JSONLHook()
    trainer = SimpleNamespace(workspace=tmp_path / "run", step=0)
    hook.on_before_train(trainer)
    hook.on_log_scalars(trainer, {"loss": 0.5})

    assert hook.file is None
    assert not (tmp_path / "run").exists()
