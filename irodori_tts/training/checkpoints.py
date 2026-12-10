"""Checkpoint files of a training run: what is saved, under which name, and what is kept.

A run saves one of three forms, chosen by the config:

- full training: one ``.pt`` file with model, optimizer and scheduler state;
- LoRA: an adapter directory (PEFT files, config, trainer state);
- Speaker Inversion: the learned embedding alone, as ``.speaker.safetensors``.

A checkpoint is written under ``<name>.partial``, flushed to disk and renamed into place,
so ``<name>`` is never a half-written checkpoint. An adapter directory additionally holds
``complete.json``, which lists the size of each of its files and the step. A directory
cannot be renamed over another one: the checkpoint being replaced is first moved to
``<name>.previous``, which :func:`recover_checkpoint` moves back if the run died before the
new one took its place.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist

from irodori_tts.config import ModelConfig, TrainConfig, dump_configs
from irodori_tts.lora import (
    LORA_METADATA_NAME,
    LORA_TRAINER_STATE_NAME,
    train_config_uses_lora,
)
from irodori_tts.speaker_inversion import (
    SPEAKER_INVERSION_SAFETENSORS_SUFFIX,
    save_speaker_inversion_checkpoint,
)

CHECKPOINT_STEP_RE = re.compile(
    rf"^checkpoint_(\d+)(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
CHECKPOINT_BEST_VAL_LOSS_RE = re.compile(
    rf"^checkpoint_best_val_loss_(\d+)_(-?\d+(?:\.\d+)?)"
    rf"(?:\.pt|{re.escape(SPEAKER_INVERSION_SAFETENSORS_SUFFIX)})?$"
)
DATALOADER_STATE_KEY = "dataloader_state"
RUNTIME_STATE_KEY = "runtime_state"
CHECKPOINT_COMPLETE_NAME = "complete.json"
PARTIAL_SUFFIX = ".partial"
PREVIOUS_SUFFIX = ".previous"


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    step: int,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    base_init: dict | None = None,
    dataloader_state: dict | None = None,
    runtime_state: dict | None = None,
) -> None:
    """Write a checkpoint in the form the config asks for (see the module docstring).

    ``base_init`` records the base checkpoint of a LoRA run, ``dataloader_state`` and
    ``runtime_state`` the position in the data for ``--resume``. A Speaker Inversion
    checkpoint holds the embedding only and cannot be resumed.
    """
    path = Path(path)
    if train_cfg.speaker_inversion_enabled:
        # The embedding writer requires the ``.speaker.safetensors`` suffix, so the file
        # keeps its name inside a staging directory.
        _publish_file(
            path,
            lambda staged: save_speaker_inversion_checkpoint(staged, model=model),
            staging_directory=True,
        )
        return

    if train_config_uses_lora(train_cfg):
        if not hasattr(model, "save_pretrained"):
            raise RuntimeError(
                "LoRA checkpoint saving requires a PEFT model with save_pretrained()."
            )

        def write_adapter(directory: Path) -> None:
            model.save_pretrained(directory)
            dump_configs(directory / "config.json", model_cfg, train_cfg)
            (directory / LORA_METADATA_NAME).write_text(
                json.dumps({"base_init": base_init}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            torch.save(
                {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": None if scheduler is None else scheduler.state_dict(),
                    "model_config": asdict(model_cfg),
                    "train_config": asdict(train_cfg),
                    "base_init": base_init,
                    DATALOADER_STATE_KEY: dataloader_state,
                    RUNTIME_STATE_KEY: runtime_state,
                },
                directory / LORA_TRAINER_STATE_NAME,
            )

        _publish_directory(path, write_adapter, step=step)
        return

    text_encoder_config = None
    pretrained_backbone = getattr(model, "pretrained_text_backbone", None)
    if pretrained_backbone is not None:
        raw_config = getattr(pretrained_backbone, "config_dict", None)
        if isinstance(raw_config, dict):
            text_encoder_config = dict(raw_config)

    _publish_file(
        path,
        lambda staged: torch.save(
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "model_config": asdict(model_cfg),
                "train_config": asdict(train_cfg),
                "text_encoder_config": text_encoder_config,
                DATALOADER_STATE_KEY: dataloader_state,
                RUNTIME_STATE_KEY: runtime_state,
            },
            staged,
        ),
    )


def recover_checkpoint(path: str | Path) -> Path:
    """Return ``path``, first moving ``<path>.previous`` back if a save that was replacing
    ``path`` stopped before the new checkpoint took its place."""
    path = Path(path)
    previous = path.with_name(path.name + PREVIOUS_SUFFIX)
    if not path.exists() and (previous / CHECKPOINT_COMPLETE_NAME).is_file():
        os.replace(previous, path)
    return path


def _fsync(path: Path) -> None:
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())


def _publish_file(
    target: Path, write: Callable[[Path], None], *, staging_directory: bool = False
) -> None:
    """Write a file through ``write(path)`` and atomically put it at ``target``."""
    stage = target.with_name(target.name + PARTIAL_SUFFIX)
    _safe_unlink(stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged = stage
        if staging_directory:
            stage.mkdir()
            staged = stage / target.name
        write(staged)
        _fsync(staged)
        os.replace(staged, target)
    finally:
        _safe_unlink(stage)


def _publish_directory(target: Path, write: Callable[[Path], None], *, step: int) -> None:
    """Fill a directory through ``write(path)``, mark it complete and put it at ``target``."""
    # An earlier interrupted save may have left the only copy under the previous name.
    recover_checkpoint(target)
    stage = target.with_name(target.name + PARTIAL_SUFFIX)
    previous = target.with_name(target.name + PREVIOUS_SUFFIX)
    _safe_unlink(stage)
    stage.mkdir(parents=True)
    try:
        write(stage)
        files = sorted(item for item in stage.rglob("*") if item.is_file())
        for item in files:
            _fsync(item)
        marker = stage / CHECKPOINT_COMPLETE_NAME
        sizes = {item.relative_to(stage).as_posix(): item.stat().st_size for item in files}
        marker.write_text(json.dumps({"files": sizes, "step": step}), encoding="utf-8")
        _fsync(marker)
        _safe_unlink(previous)
        if target.exists():
            os.replace(target, previous)
        try:
            os.replace(stage, target)
        except BaseException:
            recover_checkpoint(target)
            raise
    finally:
        _safe_unlink(stage)
    # The new checkpoint is in place; a file still held open elsewhere must not fail the run.
    shutil.rmtree(previous, ignore_errors=True)


def _rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    state = {"torch": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, torch.Tensor], device: torch.device) -> None:
    """Put back the generator states that training draws from, as stored for one rank by
    :func:`runtime_state_for_checkpoint`."""
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def runtime_state_for_checkpoint(
    *,
    epoch: int,
    sampler_epoch: int,
    epoch_step: int,
    cumulative_target_frames=None,
    device: torch.device | None = None,
    loader_generator: torch.Generator | None = None,
) -> dict:
    """Loop counters stored next to the dataloader state: the number of epochs the loop
    has started (``epoch``), the sampler epoch to restore (``sampler_epoch``: the one in
    progress) and the batches of it already trained (``epoch_step``).
    ``cumulative_target_frames`` is this rank's count; the stored value is the sum over
    ranks. With ``device``, the torch generator states of every rank are stored too
    (noise, timesteps and dropout are drawn from them; the dataset seeds its own draws),
    and with ``loader_generator`` the state of the training loader's generator, which
    orders the coming epochs when the loader shuffles by itself. Collective with DDP."""
    result = {
        "epoch": int(epoch),
        "sampler_epoch": int(sampler_epoch),
        "epoch_step": int(epoch_step),
    }
    if cumulative_target_frames is not None:
        total = cumulative_target_frames.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total)
        result["cumulative_target_frames"] = int(total.item())
    if device is not None:
        state = _rng_state(device)
        if loader_generator is not None:
            state["loader"] = loader_generator.get_state()
        rng_states = [state]
        if dist.is_available() and dist.is_initialized():
            rng_states = [None] * dist.get_world_size()
            dist.all_gather_object(rng_states, state)
        result["rng_states"] = rng_states
    return result


def _safe_unlink(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    except FileNotFoundError:
        return


def _delete_checkpoint(path: Path) -> None:
    """Delete a checkpoint together with what an interrupted save of it left behind."""
    for suffix in (PREVIOUS_SUFFIX, PARTIAL_SUFFIX, ""):
        _safe_unlink(path.with_name(path.name + suffix))


def list_periodic_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    """``(step, path)`` of the periodic checkpoints in ``output_dir``, newest first."""
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint_*"):
        match = CHECKPOINT_STEP_RE.match(path.name)
        if match is None:
            continue
        checkpoints.append((int(match.group(1)), path))
    checkpoints.sort(key=lambda item: item[0], reverse=True)
    return checkpoints


def enforce_periodic_checkpoint_limit(output_dir: Path, keep_count: int) -> None:
    """Delete all but the newest ``keep_count`` periodic checkpoints (0: keep all)."""
    if keep_count <= 0:
        return
    checkpoints = list_periodic_checkpoints(output_dir)
    for _, stale_path in checkpoints[keep_count:]:
        _delete_checkpoint(stale_path)


def list_best_val_loss_checkpoints(output_dir: Path) -> list[tuple[float, int, Path]]:
    """``(validation loss, step, path)`` of the best checkpoints in ``output_dir``, best
    first, read from the file names."""
    checkpoints: list[tuple[float, int, Path]] = []
    for path in output_dir.glob("checkpoint_best_val_loss_*"):
        match = CHECKPOINT_BEST_VAL_LOSS_RE.match(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        score = float(match.group(2))
        checkpoints.append((score, step, path))
    checkpoints.sort(key=lambda item: (item[0], item[1]))
    return checkpoints


def prune_best_val_loss_checkpoints(
    checkpoints: list[tuple[float, int, Path]],
    keep_best_n: int,
) -> list[tuple[float, int, Path]]:
    """Delete the worst checkpoints beyond ``keep_best_n`` and return the kept ones."""
    if keep_best_n <= 0:
        return checkpoints
    checkpoints = sorted(checkpoints, key=lambda item: (item[0], item[1]))
    while len(checkpoints) > keep_best_n:
        _, _, stale_path = checkpoints.pop()
        _delete_checkpoint(stale_path)
    return checkpoints


def checkpoint_path(output_dir: Path, name: str, train_cfg: TrainConfig) -> Path:
    """``output_dir/checkpoint_<name>`` in the form the run saves: a Speaker Inversion
    embedding file, a LoRA adapter directory, or a ``.pt`` training checkpoint."""
    if train_cfg.speaker_inversion_enabled:
        suffix = SPEAKER_INVERSION_SAFETENSORS_SUFFIX
    elif train_config_uses_lora(train_cfg):
        suffix = ""
    else:
        suffix = ".pt"
    return output_dir / f"checkpoint_{name}{suffix}"


def periodic_checkpoint_path(output_dir: Path, step: int, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved every ``save_every`` steps."""
    return checkpoint_path(output_dir, f"{step:07d}", train_cfg)


def best_checkpoint_path(
    output_dir: Path, *, step: int, val_loss: float, train_cfg: TrainConfig
) -> Path:
    """Path of a best-validation-loss checkpoint; the name carries step and loss."""
    return checkpoint_path(output_dir, f"best_val_loss_{step:07d}_{val_loss:.6f}", train_cfg)


def final_checkpoint_path(output_dir: Path, train_cfg: TrainConfig) -> Path:
    """Path of the checkpoint saved when training ends."""
    return checkpoint_path(output_dir, "final", train_cfg)


class CheckpointRetention:
    """Which checkpoints of a run are kept (``checkpoint_best_n``).

    With validation: the latest periodic checkpoint plus the N with the lowest validation
    loss. Without: the latest N+1 periodic checkpoints. ``checkpoint_best_n=0`` keeps every
    periodic checkpoint and saves no best checkpoint. The final checkpoint is never pruned.
    """

    def __init__(
        self,
        output_dir: Path,
        train_cfg: TrainConfig,
        *,
        has_validation: bool,
        is_main_process: bool,
    ) -> None:
        self.output_dir = output_dir
        self.train_cfg = train_cfg
        self.best_n = int(train_cfg.checkpoint_best_n)
        self.enabled = self.best_n > 0
        self.periodic_keep = 0
        if self.enabled:
            self.periodic_keep = 1 if has_validation else self.best_n + 1
        # (validation loss, step, path) of the best checkpoints on disk, best first.
        self.best: list[tuple[float, int, Path]] = []
        if not is_main_process:
            return
        if self.enabled and has_validation:
            # Best checkpoints of an earlier run in the same directory keep competing.
            self.best = prune_best_val_loss_checkpoints(
                list_best_val_loss_checkpoints(output_dir), self.best_n
            )
            print(f"Checkpoint retention: latest=1 + best_val_loss={self.best_n}.")
        elif self.enabled:
            print(
                f"Checkpoint retention: validation disabled, keep latest {self.periodic_keep} periodic checkpoints."
            )

    def prune_periodic(self) -> None:
        """Delete the periodic checkpoints beyond the newest ``periodic_keep``."""
        enforce_periodic_checkpoint_limit(self.output_dir, self.periodic_keep)

    def save_if_best(
        self, *, val_loss: float, step: int, save: Callable[[Path], None]
    ) -> Path | None:
        """Save a checkpoint through ``save(path)`` if ``val_loss`` ranks among the best N,
        and delete the one it displaces. Returns the saved path, or None."""
        if not self.enabled:
            return None

        checkpoints = sorted(self.best, key=lambda item: (item[0], item[1]))
        if len(checkpoints) >= self.best_n:
            worst_score = checkpoints[-1][0]
            if val_loss >= worst_score:
                self.best = checkpoints
                return None

        # A checkpoint already saved for this step is replaced, not ranked against itself.
        kept: list[tuple[float, int, Path]] = []
        replaced: list[Path] = []
        for score, saved_step, path in checkpoints:
            if saved_step == step:
                replaced.append(path)
                continue
            kept.append((score, saved_step, path))

        path = best_checkpoint_path(
            self.output_dir, step=step, val_loss=val_loss, train_cfg=self.train_cfg
        )
        save(path)
        # Deleted only now, so that this step has a checkpoint on disk at every moment.
        for stale_path in replaced:
            if stale_path != path:
                _delete_checkpoint(stale_path)
        kept.append((float(val_loss), int(step), path))
        self.best = prune_best_val_loss_checkpoints(kept, self.best_n)
        return path
