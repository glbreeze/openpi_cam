"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import contextlib
import gc
import logging
import os
import platform
import random
import shutil
import time

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    wandb_root_dir = os.environ.get("WANDB_DIR")
    wandb_kwargs = {"project": config.project_name}
    wandb_entity = os.environ.get("WANDB_ENTITY")
    if wandb_entity:
        wandb_kwargs["entity"] = wandb_entity
    if wandb_root_dir:
        logging.info(f"Initializing wandb with root dir: {wandb_root_dir}")
        wandb_kwargs["dir"] = wandb_root_dir
        wandb_kwargs["settings"] = wandb.Settings(root_dir=wandb_root_dir)

    wandb_id_file = ckpt_dir / "wandb_id.txt"
    if resuming and wandb_id_file.exists():
        run_id = wandb_id_file.read_text().strip()
        wandb.init(id=run_id, resume="must", **wandb_kwargs)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            **wandb_kwargs,
        )
        wandb_id_file.write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def log_preview_images(observation, *, step: int = 0):
    """Log a small camera-strip preview for the current batch to wandb."""
    images_to_log = []
    batch_size = next(iter(observation.images.values())).shape[0]
    for i in range(min(5, batch_size)):
        img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in observation.images.values()], axis=1)
        img_concatenated = img_concatenated.detach().cpu().numpy()
        images_to_log.append(wandb.Image(img_concatenated))

    wandb.log({"camera_views": images_to_log}, step=step)


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return unwrap_model(model).state_dict()


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return unwrap_model(model).parameters()


def get_model_named_parameters(model):
    """Get named parameters from model, handling DDP wrapper."""
    return unwrap_model(model).named_parameters()


class ExponentialMovingAverage:
    """Maintains an EMA copy of floating-point model state for PyTorch checkpoints."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.reset(model)

    @torch.no_grad()
    def reset(self, model):
        self.shadow = {
            name: tensor.detach().clone()
            for name, tensor in unwrap_model(model).state_dict().items()
            if torch.is_floating_point(tensor)
        }
        logging.info("Initialized PyTorch EMA: decay=%.6f tensors=%d", self.decay, len(self.shadow))

    @torch.no_grad()
    def update(self, model):
        state = unwrap_model(model).state_dict()
        seen = set()
        for name, tensor in state.items():
            if not torch.is_floating_point(tensor):
                continue
            seen.add(name)
            value = tensor.detach()
            shadow = self.shadow.get(name)
            if shadow is None or shadow.shape != value.shape or shadow.dtype != value.dtype or shadow.device != value.device:
                self.shadow[name] = value.clone()
                continue
            shadow.lerp_(value, 1.0 - self.decay)

        stale_keys = set(self.shadow) - seen
        for name in stale_keys:
            del self.shadow[name]

    @torch.no_grad()
    def load_state_dict(self, ema_state: dict[str, torch.Tensor], model):
        self.shadow = {}
        current_state = unwrap_model(model).state_dict()
        for name, current_tensor in current_state.items():
            if not torch.is_floating_point(current_tensor):
                continue
            loaded_tensor = ema_state.get(name)
            if loaded_tensor is None:
                loaded_tensor = current_tensor.detach()
            loaded_tensor = loaded_tensor.to(device=current_tensor.device, dtype=current_tensor.dtype)
            self.shadow[name] = loaded_tensor.detach().clone()
        logging.info("Loaded PyTorch EMA state: tensors=%d", len(self.shadow))

    @torch.no_grad()
    def state_dict_for_save(self, model) -> dict[str, torch.Tensor]:
        current_state = unwrap_model(model).state_dict()
        save_state = {}
        for name, tensor in current_state.items():
            value = self.shadow.get(name, tensor).detach()
            if value.device.type != "cpu":
                value = value.cpu()
            save_state[name] = value.contiguous()
        return save_state


def _parse_prefixes(raw_value: str | None) -> list[str]:
    if raw_value is None:
        return []
    return [value.strip() for value in raw_value.split(",") if value.strip()]


def _parse_lr_multipliers(raw_value: str | None) -> list[tuple[str, float]]:
    if raw_value is None:
        return []

    multipliers: list[tuple[str, float]] = []
    for entry in raw_value.split(","):
        item = entry.strip()
        if not item:
            continue
        prefix, sep, multiplier = item.partition("=")
        if not sep:
            raise ValueError(
                "OPENPI_LR_MULTIPLIERS entries must use the form '<module_prefix>=<multiplier>'"
            )
        multipliers.append((prefix.strip(), float(multiplier.strip())))
    return multipliers


def _matches_prefix(name: str, prefixes: list[str]) -> str | None:
    for prefix in prefixes:
        if prefix in name:
            return prefix   # return FIRST match
    return None
        

def apply_trainable_prefixes(model, config_prefixes: tuple[str, ...] | None = None):
    # Env var wins so users can override per-run; otherwise fall back to whatever
    # the active TrainConfig declares.
    env_prefixes = _parse_prefixes(os.environ.get("OPENPI_TRAINABLE_PREFIXES"))
    raw = env_prefixes or list(config_prefixes or ())
    # Normalize: tyro's tuple-of-str CLI override may pass a single comma-joined
    # element; split it so both `('a','b')` and `('a,b',)` behave identically.
    trainable_prefixes = [p.strip() for entry in raw for p in str(entry).split(",") if p.strip()]
    if not trainable_prefixes:
        return

    total_params = 0
    trainable_params = 0
    trainable_tensors = 0
    frozen_tensors = 0
    trainable_modules = set()

    for name, param in get_model_named_parameters(model):
        total_params += param.numel()
        matched_prefix = _matches_prefix(name, trainable_prefixes)
        should_train = matched_prefix is not None
        param.requires_grad_(should_train)
        if should_train:
            trainable_params += param.numel()
            trainable_tensors += 1
            
            trainable_modules.add(matched_prefix)
        else:
            frozen_tensors += 1
            
    print("\n=== Trainable Modules ===")
    for m in sorted(trainable_modules):
        print(m)
    print("=========================\n")

    if trainable_tensors == 0:
        raise ValueError(
            "OPENPI_TRAINABLE_PREFIXES did not match any parameters. "
            f"Prefixes: {trainable_prefixes}"
        )

    logging.info(
        "Applied trainable-prefix filter: prefixes=%s trainable_tensors=%d frozen_tensors=%d "
        "trainable_params=%d total_params=%d",
        trainable_prefixes,
        trainable_tensors,
        frozen_tensors,
        trainable_params,
        total_params,
    )


def build_optimizer(model, config: _config.TrainConfig, base_lr: float):
    named_params = [(name, param) for name, param in get_model_named_parameters(model) if param.requires_grad]
    if not named_params:
        raise ValueError("No trainable parameters remain after applying trainable-prefix filter.")

    lr_multipliers = _parse_lr_multipliers(os.environ.get("OPENPI_LR_MULTIPLIERS"))
    multiplier_to_params: dict[tuple[str, float], list[torch.nn.Parameter]] = {}
    default_params: list[torch.nn.Parameter] = []
    default_param_count = 0

    for name, param in named_params:
        matched = False
        for prefix, multiplier in lr_multipliers:
            if name.startswith(prefix):
                multiplier_to_params.setdefault((prefix, multiplier), []).append(param)
                matched = True
                break
        if not matched:
            default_params.append(param)
            default_param_count += param.numel()

    param_groups = []
    if default_params:
        param_groups.append(
            {
                "params": default_params,
                "lr": base_lr,
                "lr_multiplier": 1.0,
                "group_name": "default",
            }
        )

    for prefix, multiplier in lr_multipliers:
        group_params = multiplier_to_params.get((prefix, multiplier), [])
        if not group_params:
            continue
        param_groups.append(
            {
                "params": group_params,
                "lr": base_lr * multiplier,
                "lr_multiplier": multiplier,
                "group_name": prefix,
            }
        )

    if not param_groups:
        raise ValueError("Optimizer param groups are empty.")

    optim = torch.optim.AdamW(
        param_groups,
        lr=base_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    for group in optim.param_groups:
        group_name = group.get("group_name", "unnamed")
        lr_multiplier = group.get("lr_multiplier", 1.0)
        param_count = sum(param.numel() for param in group["params"])
        logging.info(
            "Optimizer group: name=%s lr_multiplier=%.2f param_count=%d",
            group_name,
            lr_multiplier,
            param_count,
        )

    if default_params:
        logging.info("Default optimizer group param_count=%d", default_param_count)

    return optim


def _list_checkpoint_steps(checkpoint_dir):
    return sorted(
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    )


def prune_checkpoints(checkpoint_dir, latest_step, keep_period):
    """Keep the latest checkpoint plus archived checkpoints matching keep_period."""
    checkpoint_steps = _list_checkpoint_steps(checkpoint_dir)
    keep_steps = {latest_step}
    if keep_period is not None and keep_period > 0:
        keep_steps.update(step for step in checkpoint_steps if step % keep_period == 0)

    removed_steps = []
    trimmed_steps = []
    for step in checkpoint_steps:
        if step in keep_steps:
            if step != latest_step:
                # Archived milestones only need EMA model.safetensors + assets for eval;
                # latest_step holds full resume state (optimizer.pt + training_model.safetensors).
                step_dir = checkpoint_dir / f"{step}"
                trimmed = False
                for fname in ("optimizer.pt", "training_model.safetensors"):
                    fpath = step_dir / fname
                    if fpath.exists():
                        fpath.unlink()
                        trimmed = True
                if trimmed:
                    trimmed_steps.append(step)
            continue
        shutil.rmtree(checkpoint_dir / f"{step}")
        removed_steps.append(step)

    if removed_steps or trimmed_steps:
        logging.info(
            f"Pruned rolling checkpoints: removed={removed_steps}, trimmed_eval_only={trimmed_steps}, "
            f"latest={latest_step}, keep={sorted(keep_steps)}"
        )


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config, ema=None):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    # Only save if it's time to save or if it's the final step
    if (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps:
        # Create temporary directory for atomic checkpoint saving
        final_ckpt_dir = config.checkpoint_dir / f"{global_step}"
        tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{global_step}"

        # Remove any existing temp directory and create new one
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model state using safetensors. When EMA is enabled, keep
        # model.safetensors as the inference/default weights and write raw
        # training weights separately for exact resume.
        model_to_save = unwrap_model(model)
        if ema is None:
            safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")
        else:
            safetensors.torch.save_file(ema.state_dict_for_save(model_to_save), tmp_ckpt_dir / "model.safetensors")
            safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "training_model.safetensors")

        # Save optimizer state using PyTorch format
        torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

        # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "ema_decay": config.ema_decay,
            "ema_saved": ema is not None,
            "timestamp": time.time(),
        }
        torch.save(metadata, tmp_ckpt_dir / "metadata.pt")

        # save norm stats
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

        # Atomically move temp directory to final location
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)
        prune_checkpoints(config.checkpoint_dir, latest_step=global_step, keep_period=config.keep_period)

        logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")

        # Log checkpoint to wandb
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_checkpoint(model, optimizer, checkpoint_dir, device, ema=None):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")
        training_safetensors_path = ckpt_dir / "training_model.safetensors"
        safetensors_path = training_safetensors_path if training_safetensors_path.exists() else ckpt_dir / "model.safetensors"

        if safetensors_path.exists():
            model_to_load = unwrap_model(model)
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format: %s", safetensors_path)
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        if ema is not None:
            if training_safetensors_path.exists():
                logging.info("Loading EMA state from model.safetensors...")
                ema_state = safetensors.torch.load_file(ckpt_dir / "model.safetensors", device="cpu")
                ema.load_state_dict(ema_state, model)
                del ema_state
            else:
                logging.info("Checkpoint has no separate raw training weights; initializing EMA from loaded model")
                ema.reset(model)
            torch.cuda.empty_cache()
            gc.collect()
            log_memory_usage(device, latest_step, "after_loading_ema")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    checkpoint_steps = _list_checkpoint_steps(checkpoint_dir)
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        if is_main:
            shutil.rmtree(config.checkpoint_dir)
            logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name
    if not resuming:
        # For new runs, create experiment-specific checkpoint directory
        # Default out checkpoint folder: "./checkpoints" / self.name / self.exp_name
        exp_checkpoint_dir = config.checkpoint_dir
        if is_main:
            exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
    else:
        # For resume, checkpoint_dir is already set to the experiment directory
        if is_main:
            logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)
    if use_ddp:
        dist.barrier()

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    micro_batch_size = int(os.environ.get("OPENPI_MICRO_BATCH_SIZE", config.batch_size))
    if micro_batch_size <= 0:
        raise ValueError(f"OPENPI_MICRO_BATCH_SIZE must be positive, got {micro_batch_size}")
    if config.batch_size % micro_batch_size != 0:
        raise ValueError(
            f"Global batch size ({config.batch_size}) must be divisible by micro batch size ({micro_batch_size})"
        )
    if micro_batch_size % world_size != 0:
        raise ValueError(f"Micro batch size ({micro_batch_size}) must be divisible by world size ({world_size})")

    gradient_accumulation_steps = config.batch_size // micro_batch_size
    loader_config = config if micro_batch_size == config.batch_size else dataclasses.replace(config, batch_size=micro_batch_size)
    effective_batch_size = micro_batch_size // world_size
    logging.info(
        f"Using micro batch size per GPU: {effective_batch_size} "
        f"(micro batch size across {world_size} GPUs: {micro_batch_size}, "
        f"gradient_accumulation_steps={gradient_accumulation_steps}, "
        f"effective global batch size={config.batch_size})"
    )

    # Pass the micro batch size to the data loader; gradient accumulation
    # preserves the configured global batch size seen by the optimizer.
    loader, data_config = build_datasets(loader_config)

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        # Update dtype to match pytorch_training_precision
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Set memory allocation configuration
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    # Load weights from weight_loader if specified (for fine-tuning)
    if config.pytorch_weight_path is not None:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")

        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")

        missing, unexpected = safetensors.torch.load_model(
            model,
            model_path,
            strict=False,  # ----- change to non strict load ------
        )

        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

        allowed_missing = [
            "cross_view_fusion",
            "view_embedding",
            "cam_pose_encoder",
            "ray_embed",
            "aux_point_head",
        ]
        for key in missing:
            if not any(name in key for name in allowed_missing):
                raise ValueError(f"Unexpected missing key: {key}")
        if missing:
            logging.info(f"--- model loading ---- Missing keys (expected for new modules): {missing}")
        if unexpected:
            logging.warning(f"--- model loading ---- Unexpected keys in checkpoint: {unexpected}")
    apply_trainable_prefixes(model, config_prefixes=getattr(config, "trainable_prefixes", ()))

    # Freeze stage-one parameters before DDP builds its gradient buckets.
    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,  # Enable for memory efficiency
            static_graph=world_size >= 8,  # Enable for 8+ GPUs
        )

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer with config parameters
    optim = build_optimizer(model, config, peak_lr)

    ema = None
    if config.ema_decay is not None:
        if not 0.0 <= config.ema_decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {config.ema_decay}")
        ema = ExponentialMovingAverage(model, config.ema_decay)

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device, ema=ema)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, micro_batch_size={micro_batch_size}, "
            f"per_gpu_micro_batch_size={effective_batch_size}, "
            f"gradient_accumulation_steps={gradient_accumulation_steps}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        if ema is not None:
            logging.info(f"PyTorch EMA enabled: decay={config.ema_decay}")
        else:
            logging.info("PyTorch EMA disabled")
        logging.info(f"Training precision: {model_cfg.dtype}")

    def get_module_loss_breakdown():
        module = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        return getattr(module, "last_loss_breakdown", {})

    # Training loop - iterate until we reach num_train_steps
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )
    preview_logged = resuming or (not config.wandb_enabled)
    accumulation_count = 0
    accumulated_loss = 0.0

    while global_step < config.num_train_steps:
        # Set epoch for distributed training
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step * gradient_accumulation_steps // len(loader))

        for observation, actions in loader:
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            # The unified data loader returns (observation, actions) tuple
            observation = jax.tree.map(lambda x: x.to(device, non_blocking=True), observation)  # noqa: PLW2901
            actions = actions.to(torch.float32)  # noqa: PLW2901
            actions = actions.to(device, non_blocking=True)  # noqa: PLW2901

            if is_main and not preview_logged:
                log_preview_images(observation, step=global_step)
                preview_logged = True
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logging.info("Logged preview images from the first training batch")

            # Update LR
            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step) * pg.get("lr_multiplier", 1.0)

            # Forward pass
            losses = model(observation, actions)
            # Ensure losses is a tensor and handle different return types
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)

            loss = losses.mean()
            scaled_loss = loss / gradient_accumulation_steps
            accumulated_loss += loss.item()
            accumulation_count += 1

            # Backward pass
            should_step = accumulation_count == gradient_accumulation_steps
            sync_context = model.no_sync() if use_ddp and not should_step else contextlib.nullcontext()
            with sync_context:
                scaled_loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            if not should_step:
                continue

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)

            # Optimizer step
            optim.step()
            if ema is not None:
                ema.update(model)
            optim.zero_grad(set_to_none=True)

            # Clear gradients more aggressively
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad = None

            # Collect stats
            if is_main:
                info = {
                    "loss": accumulated_loss / gradient_accumulation_steps,
                    "learning_rate": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                }
                for key, value in get_module_loss_breakdown().items():
                    if isinstance(value, int | float):
                        info[key] = float(value)
                infos.append(info)

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                extra_metric_keys = (
                    "action_loss",
                    "action_loss_raw",
                    "aux_loss",
                    "aux_gt_loss",
                    "aux_pi3x_loss",
                    "aux_xy_loss",
                    "aux_z_loss",
                    "aux_scale_mean",
                    "aux_gt_frac",
                    "aux_pi3x_frac",
                )
                avg_extra_metrics = {}
                for key in extra_metric_keys:
                    vals = [info[key] for info in infos if key in info]
                    if vals:
                        avg_extra_metrics[key] = sum(vals) / len(vals)
                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                )
                if avg_extra_metrics:
                    logging.info(
                        "loss_breakdown "
                        + " ".join(f"{key}={value:.4f}" for key, value in avg_extra_metrics.items())
                    )

                # Log to wandb
                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    log_payload.update(avg_extra_metrics)
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            accumulation_count = 0
            accumulated_loss = 0.0
            # Save checkpoint using the new mechanism
            save_checkpoint(model, optim, global_step, config, is_main, data_config, ema=ema)

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # Finish wandb run
    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
