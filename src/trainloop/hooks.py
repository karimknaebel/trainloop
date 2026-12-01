import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from numbers import Number
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    set_model_state_dict,
)
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

try:
    import wandb
except ImportError:
    # only needed for WandbHook
    pass

try:
    import numpy as np
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    # only needed for TensorBoardHook
    pass

try:
    from PIL import Image
    from PIL.Image import Image as PILImage
except ImportError:
    # only needed for WandbHook and TensorBoardHook image conversion
    pass

from .trainer import BaseTrainer, Records
from .utils import (
    flatten_nested_dict,
    key_average,
    log_state_dict_incompatible_keys,
)


def _dist_is_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def _dist_world_size() -> int:
    return dist.get_world_size() if _dist_is_initialized() else 1


def _dist_rank() -> int:
    return dist.get_rank() if _dist_is_initialized() else 0


def _dist_barrier() -> None:
    if _dist_is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


class BaseHook:
    """Lifecycle hooks for `BaseTrainer`."""

    def on_before_train(self, trainer: BaseTrainer):
        pass

    def on_before_step(self, trainer: BaseTrainer):
        pass

    def on_before_optimizer_step(self, trainer: BaseTrainer):
        pass

    def on_after_step(self, trainer: BaseTrainer):
        pass

    def on_after_train(self, trainer: BaseTrainer):
        pass

    def on_log_scalars(
        self, trainer: BaseTrainer, records: dict, dry_run: bool = False
    ):
        pass

    def on_log_images(self, trainer: BaseTrainer, records: dict, dry_run: bool = False):
        pass

    def on_state_dict(self, trainer: BaseTrainer, state_dict: dict):
        pass

    def on_load_state_dict(self, trainer: BaseTrainer, state_dict: dict):
        pass


@dataclass(frozen=True)
class TrainingStats:
    loss: float
    grad_norm: float | None
    step_time: float
    data_time: float
    non_finite_grad_retries: float
    cuda_max_memory: float | None
    records: Records
    param_groups: list[dict[str, Any]]


class StatsHook(BaseHook):
    """Aggregate training stats and pass them to a callback.

    Args:
        interval: Emit stats every N steps.
        sync: If True, aggregate stats across distributed ranks.
        callback: Function called with the trainer and aggregated stats.
    """

    def __init__(
        self,
        callback: Callable[[BaseTrainer, TrainingStats], None],
        interval: int = 10,
        sync: bool = True,
        param_group_keys: Sequence[str] = ("name", "lr"),
    ):
        self.interval = interval
        self.sync = sync
        self.callback = callback
        self.param_group_keys = tuple(param_group_keys)
        self.reset()

    def reset(self):
        self.losses = []
        self.records_ls = []
        self.grad_norms = []
        self.data_times = []
        self.step_times = []
        self.non_finite_grad_retries = []
        self.cuda_max_memories = []

    def on_before_step(self, trainer: BaseTrainer):
        super().on_before_step(trainer)
        self.param_groups = [
            {k: param_group[k] for k in self.param_group_keys if k in param_group}
            for param_group in trainer.optimizer.param_groups
        ]  # record the LR before the scheduler steps

    def on_after_step(self, trainer: BaseTrainer):
        # collect and aggregate over accumulation steps
        self.losses.append(torch.stack(trainer.step_info["loss"]).mean())
        if trainer.grad_clip is not None:
            self.grad_norms.append(trainer.step_info["grad_norm"])
        self.records_ls.append(key_average(trainer.step_info["records"]))
        self.data_times.append(sum(trainer.step_info["data_time"]))  # total
        self.step_times.append(trainer.step_info["step_time"])
        self.non_finite_grad_retries.append(
            trainer.step_info["non_finite_grad_retries"]
        )
        if "cuda_max_memory" in trainer.step_info:
            self.cuda_max_memories.append(trainer.step_info["cuda_max_memory"])

        if trainer.step % self.interval == 0 or trainer.step == trainer.max_steps:
            # aggregate over steps
            loss = torch.stack(self.losses).mean()
            grad_norm = torch.stack(self.grad_norms).mean() if self.grad_norms else None
            records = key_average(self.records_ls)
            data_time = sum(self.data_times) / len(self.data_times)
            step_time = sum(self.step_times) / len(self.step_times)
            non_finite_grad_retries = sum(self.non_finite_grad_retries) / len(
                self.non_finite_grad_retries
            )
            cuda_max_memory = (
                max(self.cuda_max_memories) if self.cuda_max_memories else None
            )

            if self.sync and _dist_world_size() > 1:
                # aggregate accross all ranks
                dist.all_reduce(loss, op=dist.ReduceOp.AVG)
                if grad_norm is not None:
                    dist.all_reduce(grad_norm, op=dist.ReduceOp.AVG)

                gathered = [None] * dist.get_world_size()
                dist.all_gather_object(
                    gathered,
                    {
                        "records": records,
                        "data_time": data_time,
                        "step_time": step_time,
                        "non_finite_grad_retries": non_finite_grad_retries,
                        "cuda_max_memory": cuda_max_memory,
                    },
                )
                records = key_average([stat["records"] for stat in gathered])
                data_time = sum(stat["data_time"] for stat in gathered) / len(gathered)
                step_time = sum(stat["step_time"] for stat in gathered) / len(gathered)
                non_finite_grad_retries = sum(
                    stat["non_finite_grad_retries"] for stat in gathered
                ) / len(gathered)
                if "cuda_max_memory" in trainer.step_info:
                    cuda_max_memory = max(stat["cuda_max_memory"] for stat in gathered)

            self.callback(
                trainer,
                TrainingStats(
                    loss=loss.item(),
                    grad_norm=grad_norm.item() if grad_norm is not None else None,
                    step_time=step_time,
                    data_time=data_time,
                    non_finite_grad_retries=non_finite_grad_retries,
                    cuda_max_memory=cuda_max_memory,
                    records=records,
                    param_groups=self.param_groups,
                ),
            )
            self.reset()


class ETATracker:
    def __init__(self, warmup_steps: int):
        """Track ETA across training steps after a warmup period.

        Args:
            warmup_steps: Number of steps to skip before timing begins.
        """
        assert warmup_steps > 0, "Warmup steps must be greater than 0"
        self.warmup_steps = warmup_steps
        self.steps = 0
        self.timing_start = None
        self.timed_steps = 0

    def step(self):
        self.steps += 1
        if self.steps == self.warmup_steps:
            self.timing_start = time.perf_counter()
        if self.steps > self.warmup_steps:
            self.timed_steps += 1

    def get_eta(self, steps_remaining: int):
        if self.timed_steps == 0:
            return None

        elapsed = time.perf_counter() - self.timing_start
        avg_step_time = elapsed / self.timed_steps
        eta_seconds = avg_step_time * steps_remaining
        return timedelta(seconds=int(eta_seconds))


class ProgressHook(StatsHook):
    """Log progress to stdout with optional metrics, ETA, and memory.

    Args:
        interval: Log every N steps.
        with_records: Include per-step records in the log line.
        sync: If True, aggregate across distributed ranks.
        eta_warmup: Steps to warm up ETA calculation.
        show_units: Whether to print units (s, GiB) alongside values.
    """

    def __init__(
        self,
        interval: int = 1,
        with_records: bool = False,
        sync: bool = False,
        eta_warmup: int = 10,
        show_units: bool = True,
        param_group_keys: Sequence[str] = ("name", "lr"),
    ):
        super().__init__(
            self.log_progress,
            interval=interval,
            sync=sync,
            param_group_keys=param_group_keys,
        )
        self.with_records = with_records
        self.eta_warmup = eta_warmup
        self.show_units = show_units

    def on_before_train(self, trainer: BaseTrainer):
        super().on_before_train(trainer)
        trainer.logger.info("=> Starting training ...")
        self.eta_tracker = ETATracker(warmup_steps=self.eta_warmup)

    def on_after_train(self, trainer: BaseTrainer):
        super().on_after_train(trainer)
        trainer.logger.info("=> Finished training")

    def on_after_step(self, trainer: BaseTrainer):
        self.eta_tracker.step()  # should be called before log_progress
        super().on_after_step(trainer)

    def log_progress(self, trainer: BaseTrainer, stats: TrainingStats):
        eta = self.eta_tracker.get_eta(trainer.max_steps - trainer.step)
        trainer.logger.info(
            f"Step {trainer.step}/{trainer.max_steps}:"
            + f" step {stats.step_time:.4f}{'s' if self.show_units else ''} data {stats.data_time:.4f}{'s' if self.show_units else ''}"
            + (f" eta {eta}" if eta is not None else "")
            + (
                f" mem {stats.cuda_max_memory:#.3g}{'GiB' if self.show_units else ''}"
                if stats.cuda_max_memory is not None
                else ""
            )
            + f" loss {stats.loss:.4f}"
            + (
                f" grad_norm {stats.grad_norm:.4f}"
                if stats.grad_norm is not None
                else ""
            )
            + (
                " "
                + " ".join(
                    f"lr/{group.get('name', f'group_{i}')} {group['lr']:.2e}"
                    for i, group in enumerate(stats.param_groups)
                    if "lr" in group
                )
            )
            + (
                (
                    " | "
                    + " ".join(
                        f"{'/'.join(k)} {f'{v:#.4g}' if isinstance(v, Number) else v}"
                        for k, v in flatten_nested_dict(stats.records).items()
                    )
                )
                if self.with_records
                else ""
            )
        )


class CheckpointingHook(BaseHook):
    """Save and optionally restore checkpoints at regular intervals.

    Args:
        interval: Save every ``interval`` steps.
        keep_previous: Keep the last N checkpoints in addition to the latest.
        keep_interval: Save and keep checkpoints every ``keep_interval`` steps.
        keep_steps: Save and keep checkpoints at these explicit step numbers.
        path: Directory (relative to workspace unless absolute) for checkpoints.
        load: Path to load at startup or ``\"latest\"`` to auto-resume.
        exit_signals: Signals that trigger a checkpoint then exit.
        exit_code: Exit code after handling an exit signal.
        exit_wait: Optional sleep before exit (useful for schedulers).
    """

    def __init__(
        self,
        interval: int,
        keep_previous: int = 0,  # keep N previous checkpoints
        keep_interval: int = 0,  # save and keep checkpoints of every N-th step
        keep_steps: Sequence[int]
        | None = None,  # save and keep checkpoints at these steps
        path: Path | str = "checkpoints",
        load: Path | str | Literal["latest"] | None = "latest",
        exit_signals: list[signal.Signals] | signal.Signals | None = None,
        exit_code: int | Literal["128+signal"] = "128+signal",
        exit_wait: timedelta | float = 0.0,
    ):
        assert interval > 0
        assert keep_previous >= 0
        self.interval = interval
        self.keep_previous = keep_previous
        self.keep_interval = keep_interval
        self.keep_steps = set(keep_steps or [])
        self.path = Path(path)
        self.load_path = Path(load) if load is not None else None

        self.local_exit_signal: signal.Signals = -1  # not a valid value
        exit_signals = exit_signals if exit_signals is not None else []
        if not isinstance(exit_signals, Iterable):
            exit_signals = [exit_signals]
        for sig in exit_signals:
            signal.signal(sig, lambda *args: setattr(self, "local_exit_signal", sig))
        self.has_exit_signal_handlers = len(exit_signals) > 0
        self.exit_code = exit_code
        self.exit_wait = (
            exit_wait.total_seconds() if isinstance(exit_wait, timedelta) else exit_wait
        )

    def on_before_train(self, trainer: BaseTrainer):
        if self.has_exit_signal_handlers:
            # micro optimization: allocate signal tensor only once
            self.dist_exit_signal = torch.tensor(
                self.local_exit_signal, dtype=torch.int32, device=trainer.device
            )
        load_path = self.load_path
        if load_path is not None:
            # handles 'latest' and regular checkpoints
            if len(load_path.parts) == 1 and not load_path.is_absolute():
                load_path = self.path / load_path
                if not load_path.is_absolute():
                    assert trainer.workspace is not None
                    load_path = trainer.workspace / load_path
            if not load_path.is_dir():
                # nonexistent path is only ok if we're loading the 'latest' checkpoint
                assert str(self.load_path) == "latest", (
                    f"Checkpoint path {load_path} does not exist"
                )
                return

            trainer.logger.info(f"=> Loading checkpoint from {load_path} ...")
            state_dict = {
                file.with_suffix("").name: torch.load(file, map_location=trainer.device)
                for file in load_path.iterdir()
                if file.is_file() and file.suffix == ".pt"
            }
            trainer.logger.debug(f"Checkpoint contains: {', '.join(state_dict.keys())}")
            trainer.load_state_dict(state_dict)

    def on_before_step(self, trainer: BaseTrainer):
        if self.has_exit_signal_handlers:
            self.dist_exit_signal.fill_(self.local_exit_signal)
            if _dist_world_size() > 1:
                # micro optimization: reduce async during step and read after step
                self.dist_exit_signal_work = dist.all_reduce(
                    self.dist_exit_signal, op=dist.ReduceOp.MAX, async_op=True
                )
            else:
                self.dist_exit_signal_work = None

    def on_after_step(self, trainer: BaseTrainer):
        save_and_exit = False
        if self.has_exit_signal_handlers:
            if self.dist_exit_signal_work is not None:
                self.dist_exit_signal_work.wait()
            exit_signal = self.dist_exit_signal.item()
            save_and_exit = exit_signal != -1

        # NOTE: Check if last step here (not in on_after_train) to avoid saving twice
        should_keep = trainer.step in self.keep_steps or (
            self.keep_interval > 0 and trainer.step % self.keep_interval == 0
        )
        should_save = (
            trainer.step % self.interval == 0
            or trainer.step == trainer.max_steps
            or should_keep
            or save_and_exit
        )
        if should_save:
            if save_and_exit:
                trainer.logger.info(
                    f"=> Caught signal {exit_signal}. Saving checkpoint before exit ..."
                )
            self._save_checkpoint(
                trainer,
                keep=should_keep,
            )
            if save_and_exit:
                _dist_barrier()
                if self.exit_wait > 0:
                    trainer.logger.info(
                        f"=> Waiting {self.exit_wait:.0f} seconds before exit ..."
                    )
                    time.sleep(self.exit_wait)  # try wait for the Slurm job timeout
                exit_code = (
                    128 + exit_signal
                    if self.exit_code == "128+signal"
                    else sys.exit(self.exit_code)
                )
                trainer.logger.info(f"=> Exiting (code: {exit_code})")
                sys.exit(exit_code)

    def _save_checkpoint(self, trainer: BaseTrainer, keep: bool):
        """Save a model checkpoint.

        Raises only if writing the current checkpoint fails. Issues encountered
        while retaining or pruning older checkpoints are logged but not raised.
        """

        _dist_barrier()

        state_dict = trainer.state_dict()

        # TODO: all rank gathered states
        # gathered_random_states = [None] * dist.get_world_size()
        # dist.gather_object(
        #     get_random_state(),
        #     gathered_random_states if dist.get_rank() == 0 else None,
        #     dst=0,
        # )

        if _dist_rank() == 0:
            # make dir
            save_path = self.path / str(trainer.step)
            if not save_path.is_absolute():
                assert trainer.workspace is not None
                save_path = trainer.workspace / save_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            trainer.logger.info(f"=> Saving checkpoint to {save_path} ...")

            # save
            tmp_save_path = self._get_tmp_save_dir(save_path)
            for name, sub_state_dict in state_dict.items():
                torch.save(sub_state_dict, tmp_save_path / f"{name}.pt")
            tmp_save_path.rename(save_path)

            # symlink latest
            latest_symlink = save_path.parent / "latest"
            if latest_symlink.is_symlink():
                latest_symlink.unlink()
            if latest_symlink.exists():
                trainer.logger.error(
                    f"{latest_symlink} already exists and is not a symlink. Will not create 'latest' symlink."
                )
            else:
                latest_symlink.symlink_to(save_path.name, target_is_directory=True)

            if keep:
                keep_path = save_path.with_name(save_path.name + "_keep")
                trainer.logger.info(
                    f"=> Marking checkpoint for keeping {keep_path} ..."
                )
                # retain checkpoint via symlink
                try:
                    save_path.rename(keep_path)
                    save_path.symlink_to(keep_path.name, target_is_directory=True)
                except Exception:
                    trainer.logger.exception(
                        f"Could not rename/symlink checkpoint for keeping {keep_path} ..."
                    )
                # # retain checkpoint via hard-linked copy (saves space, survives pruning of original)
                # try:
                #     shutil.copytree(save_path, keep_path, copy_function=os.link)
                # except Exception:
                #     trainer.logger.exception(
                #         f"Could not copy checkpoint for keeping {keep_path} ..."
                #     )

            # prune
            prev_ckpts = sorted(
                [
                    p
                    for p in save_path.parent.iterdir()
                    if p.is_dir()
                    and self._is_int(p.name)
                    and int(p.name) < trainer.step
                ],
                key=lambda p: int(p.name),
            )
            for p in (
                prev_ckpts[: -self.keep_previous]
                if self.keep_previous > 0
                else prev_ckpts
            ):
                trainer.logger.info(f"=> Pruning checkpoint {p} ...")
                try:
                    if p.is_symlink():
                        p.unlink()
                    else:
                        shutil.rmtree(p)
                except Exception:
                    trainer.logger.exception(f"Could not remove {p}")

    @staticmethod
    def _get_tmp_save_dir(path: Path):
        mask = os.umask(0)  # only way to get the umask is to set it
        os.umask(mask)
        tmp_save_path = Path(
            tempfile.mkdtemp(prefix=path.name + ".tmp.", dir=path.parent)
        )
        os.chmod(tmp_save_path, 0o777 & ~mask)  # set default mkdir permissions
        return tmp_save_path

    @staticmethod
    def _is_int(s: str):
        try:
            int(s)  # let's make absolutely sure that constructing and int will work
            return str.isdecimal(s)  # this filters out stuff like '+3' and '-3'
        except ValueError:
            return False


class CUDAMaxMemoryHook(BaseHook):
    """Record peak CUDA memory per step into ``trainer.step_info``."""

    def on_before_step(self, trainer: BaseTrainer):
        torch.cuda.reset_peak_memory_stats(trainer.device)

    def on_after_step(self, trainer: BaseTrainer):
        trainer.step_info["cuda_max_memory"] = torch.cuda.max_memory_allocated(
            trainer.device
        ) / (1024**3)  # GiB


class EMAHook(BaseHook):
    """Maintain an exponential moving average of model weights.

    Args:
        decay: EMA decay rate.
        use_buffers: Whether to include model buffers in the EMA.
        name: Name used for the EMA state in the trainer state dict.
    """

    def __init__(
        self, decay: float = 0.999, use_buffers: bool = False, name: str = "ema"
    ):
        self.decay = decay
        self.use_buffers = use_buffers
        self.name = name

    def on_before_train(self, trainer: BaseTrainer):
        trainer.logger.info(f"=> Creating EMA model {self.name!r} ...")
        # NOTE: AveragedModel does not seem to support FSDP. It will crash here.
        # NOTE: AveragedModel's deepcopy clears _compiled_call_impl; compiled trainer.model does not imply compiled ema_model.
        self.ema_model = AveragedModel(
            trainer.model,
            multi_avg_fn=get_ema_multi_avg_fn(self.decay),
            use_buffers=self.use_buffers,
        )
        # TODO: could be useful to implement a decay warmup via custom avg_fn

    def on_after_step(self, trainer: BaseTrainer):
        self.ema_model.update_parameters(trainer.model)

    def on_load_state_dict(self, trainer: BaseTrainer, state_dict: dict):
        trainer.logger.info(f"=> Loading EMA model {self.name!r} state ...")
        incompatible_keys = set_model_state_dict(self.ema_model, state_dict[self.name])
        # This currently doesn't do anything because strict=True is implicit.
        log_state_dict_incompatible_keys(
            trainer.logger,
            incompatible_keys.missing_keys,
            incompatible_keys.unexpected_keys,
        )

    def on_state_dict(self, trainer: BaseTrainer, state_dict: dict):
        if self.name in state_dict:
            raise ValueError(f"State dict key {self.name!r} already exists")
        # Note: sadly, we need to keep the AveragedModel wrapper, to save its n_averaged buffer
        state_dict[self.name] = get_model_state_dict(self.ema_model)


class WandbHook(BaseHook):
    """Log metrics and images to Weights & Biases (rank 0 only).

    Nested scalar key components are joined with ``/``. Avoid ``/`` within an
    individual component because it is also W&B's panel namespace separator.

    Args:
        project: W&B project name.
        config: Optional config dict or JSON file path to log.
        tags: Optional tag list.
        image_format: File format for images or a callable taking the flattened
            image key and returning the format.
        **wandb_kwargs: Extra arguments forwarded to ``wandb.init``.
    """

    def __init__(
        self,
        project: str,
        config: dict[str, Any] | str | None = None,
        tags: Sequence[str] | None = None,
        image_format: str | None | Callable[[tuple[str, ...]], str | None] = "png",
        **wandb_kwargs,
    ):
        self.project = project
        self.config = config
        self.tags = () if tags is None else tags
        if callable(image_format):
            self.image_format = image_format
        else:
            self.image_format = lambda _: image_format
        self.wandb_kwargs = wandb_kwargs

    def on_before_train(self, trainer: BaseTrainer):
        if _dist_rank() == 0:
            wandb_run_id = self._load_wandb_run_id(trainer)

            tags = os.getenv("WANDB_TAGS", "")
            tags = list(self.tags) + (tags.split(",") if tags else [])  # concat
            tags = list(dict.fromkeys(tags))  # deduplicate while preserving order

            # it seems that we should use resume_from={run_id}?_{step} in wandb.init instead, but it's not well documented
            self.wandb = wandb.init(
                project=os.getenv("WANDB_PROJECT", self.project),
                dir=os.getenv("WANDB_DIR", trainer.workspace),
                id=os.getenv("WANDB_RUN_ID", wandb_run_id),
                resume=os.getenv("WANDB_RESUME", "must" if wandb_run_id else None),
                config=self.config,
                tags=tags,
                **self.wandb_kwargs,
            )
            if not self.wandb.disabled:
                self._save_wandb_run_id(trainer, self.wandb.id)

    def on_after_train(self, trainer: BaseTrainer):
        if _dist_rank() == 0:
            self.wandb.finish()

    def on_log_scalars(
        self, trainer: BaseTrainer, records: dict, dry_run: bool = False
    ):
        if _dist_rank() == 0:
            data = {"/".join(k): v for k, v in flatten_nested_dict(records).items()}
            if not dry_run:
                self.wandb.log(data, step=trainer.step)
            else:
                trainer.logger.debug(f"Dry run log. Would log: {data}")

    def on_log_images(self, trainer: BaseTrainer, records: dict, dry_run: bool = False):
        """Note that the final component of each flattened key becomes the image caption,
        and the remaining components become the W&B key. For example,
        ``foo/bar/name1`` and ``foo/bar/name2`` are logged as two images under
        ``foo/bar``, so W&B displays them together in one panel.

        The list is replaced rather than extended when the same W&B key is logged
        again at the same step. Callers should therefore collect all images for a
        panel and pass them in a single call per step.
        """
        if _dist_rank() == 0:
            wandb_data = {}
            for k, img in flatten_nested_dict(records).items():
                file_type = self.image_format(k)
                wandb_data.setdefault("/".join(k[:-1]), []).append(
                    wandb.Image(
                        self._ensure_jpeg_compatible(img)
                        if file_type in ["jpg", "jpeg"]
                        else img,
                        caption=k[-1],
                        file_type=file_type,
                    )
                )

            if not dry_run:
                self.wandb.log(wandb_data, step=trainer.step)
            else:
                trainer.logger.debug(f"Dry run log. Would log: {wandb_data}")

    @staticmethod
    def _ensure_jpeg_compatible(img: "PILImage", bg_color: tuple = (255, 255, 255)):
        if img.mode in ("RGB", "L"):
            return img
        elif img.mode in ("RGBA", "LA"):
            background = Image.new("RGB", img.size, bg_color)
            background.paste(img, mask=img.getchannel("A"))
            return background
        else:
            warnings.warn(
                f"Trying to convert {img.mode} to RGB in a best-effort manner."
            )
            return img.convert("RGB")

    @staticmethod
    def _wandb_run_id_file_name(trainer: BaseTrainer):
        return trainer.workspace / "wandb_run_id"

    @classmethod
    def _save_wandb_run_id(cls, trainer: BaseTrainer, run_id: str):
        cls._wandb_run_id_file_name(trainer).write_text(run_id)

    @classmethod
    def _load_wandb_run_id(cls, trainer: BaseTrainer):
        f = cls._wandb_run_id_file_name(trainer)
        if f.exists():
            return f.read_text()
        return None


class TensorBoardHook(BaseHook):
    """Log metrics and images to TensorBoard (rank 0 only).

    Nested namespace components are joined with ``namespace_separator`` and
    the final name is separated with ``/``. Avoid these separators within
    individual keys because TensorBoard uses them to organize tags.

    Args:
        texts: Optional text values to log when training starts.
        namespace_separator: Separator for nested tag prefixes; the final TensorBoard
            name boundary is always "/".
    """

    def __init__(
        self,
        texts: dict[str, Any] | None = None,
        namespace_separator: str = "/",
    ):
        self.writer = None
        self.purge_step = None
        self.texts = texts
        self.namespace_separator = namespace_separator

    def on_before_train(self, trainer: BaseTrainer):
        if _dist_rank() == 0:
            self._open_writer(trainer)
            for k, v in (self.texts or {}).items():
                self.writer.add_text(k, str(v))
            self.writer.flush()

    def on_load_state_dict(self, trainer: BaseTrainer, state_dict: dict):
        self.purge_step = trainer.step + 1  # the step that will be logged next
        if self.writer is not None:
            self.writer.close()
            self._open_writer(trainer)

    def on_after_train(self, trainer: BaseTrainer):
        if self.writer is None:
            return

        self.writer.close()
        self.writer = None

    def on_log_scalars(
        self, trainer: BaseTrainer, records: dict, dry_run: bool = False
    ):
        if self.writer is None:
            return

        data = {self._format_tag(k): v for k, v in flatten_nested_dict(records).items()}
        if not dry_run:
            for k, v in data.items():
                self.writer.add_scalar(k, v, global_step=trainer.step)
            self.writer.flush()
        else:
            trainer.logger.debug(f"Dry run log. Would log: {data}")

    def on_log_images(self, trainer: BaseTrainer, records: dict, dry_run: bool = False):
        if self.writer is None:
            return

        data = {
            self._format_tag((*k, "image")): np.asarray(self._pil_to_rgb(v))
            for k, v in flatten_nested_dict(records).items()
        }
        if not dry_run:
            for k, v in data.items():
                self.writer.add_image(k, v, global_step=trainer.step, dataformats="HWC")
            self.writer.flush()
        else:
            trainer.logger.debug(f"Dry run log. Would log: {data}")

    def _open_writer(self, trainer: BaseTrainer):
        self.writer = SummaryWriter(
            log_dir=str(trainer.workspace),
            purge_step=self.purge_step,
            max_queue=1_000,  # we already flush after every step
        )
        self.purge_step = None

    def _format_tag(self, key: tuple[str, ...]):
        *namespace, name = key
        return (
            f"{self.namespace_separator.join(namespace)}/{name}" if namespace else name
        )

    @staticmethod
    def _pil_to_rgb(img: "PILImage", bg_color: tuple = (255, 255, 255)):
        if img.mode == "RGB":
            return img
        elif img.mode == "L":
            return img.convert("RGB")
        elif img.mode in ("RGBA", "LA"):
            background = Image.new("RGB", img.size, bg_color)
            background.paste(img, mask=img.getchannel("A"))
            return background
        else:
            warnings.warn(
                f"Trying to convert {img.mode} to RGB in a best-effort manner."
            )
            return img.convert("RGB")


class JSONLHook(BaseHook):
    """Log nested scalar records to a JSONL file (rank 0 only)."""

    def __init__(self, filename: str = "metrics.jsonl"):
        self.filename = filename
        self.file = None

    def on_before_train(self, trainer: BaseTrainer):
        if _dist_rank() == 0:
            path = trainer.workspace / self.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("a", encoding="utf-8")

    def on_after_train(self, trainer: BaseTrainer):
        if self.file is None:
            return

        self.file.close()
        self.file = None

    def on_log_scalars(
        self, trainer: BaseTrainer, records: dict, dry_run: bool = False
    ):
        if self.file is None:
            return

        data, non_finite = self._split_non_finite(records)
        event = {
            "step": trainer.step,
            "wall_time": time.time(),
            "data": data,
        }
        if non_finite:
            event["non_finite"] = non_finite
        if dry_run:
            trainer.logger.debug(f"Dry run log. Would log: {event}")
            return

        self.file.write(
            json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n"
        )
        self.file.flush()

    @classmethod
    def _split_non_finite(cls, value):
        if isinstance(value, dict):
            data = {}
            non_finite = {}
            for k, v in value.items():
                data[k], non_finite_value = cls._split_non_finite(v)
                if non_finite_value:
                    non_finite[k] = non_finite_value
            return data, non_finite
        if isinstance(value, float) and not math.isfinite(value):
            return None, (
                "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
            )
        return value, None


class ImageFileLoggerHook(BaseHook):
    """Persist logged images to ``workspace/visualizations`` on rank 0.

    Args:
        image_format: File extension or callable taking the flattened image key.
    """

    def __init__(
        self,
        image_format: str | Callable[[tuple[str, ...]], str] = "png",
    ):
        if callable(image_format):
            self.image_format = image_format
        else:
            self.image_format = lambda _: image_format

    def on_log_images(self, trainer: BaseTrainer, records: dict, dry_run: bool = False):
        if _dist_rank() == 0:
            for k, img in flatten_nested_dict(records).items():
                p = trainer.workspace / "visualizations" / str(trainer.step) / Path(*k)
                p = Path(str(p) + "." + self.image_format(k))
                if not dry_run:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    img.save(p)
                else:
                    trainer.logger.debug(f"Dry run log. Would save {img} to: {p}")
