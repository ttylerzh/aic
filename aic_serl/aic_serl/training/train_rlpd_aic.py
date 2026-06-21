from __future__ import annotations

import argparse
import atexit
import copy
from dataclasses import replace
import glob
import os
from pathlib import Path
import pickle as pkl
import re
import time
from typing import Any

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import tqdm
from flax.core import frozen_dict

from serl_launcher.utils.timer_utils import Timer

from aic_serl.adapters import SerlObservationSpec
from aic_serl.configs import (
    CableInsertionTrainConfig,
    make_cable_insertion_observation_spec,
)
from aic_serl.demos.transition_recorder import add_obs_horizon
from aic_serl.envs import FakeAICEnv


if not hasattr(jax, "tree_map"):
    jax.tree_map = jax.tree_util.tree_map


def concat_batches(offline_batch, online_batch, axis=1):
    if not isinstance(offline_batch, dict):
        offline_batch = offline_batch.unfreeze()
    if not isinstance(online_batch, dict):
        online_batch = online_batch.unfreeze()

    batch = {}
    for key, offline_value in offline_batch.items():
        online_value = online_batch[key]
        if isinstance(offline_value, dict):
            batch[key] = concat_batches(offline_value, online_value, axis=axis)
        else:
            batch[key] = jnp.concatenate((offline_value, online_value), axis=axis)
    return frozen_dict.freeze(batch)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.actor:
        raise SystemExit(
            "AIC online actor runs inside aic_serl.policies.HilSerlPolicy. "
            "Start this command with --learner, then run aic_model with "
            "AIC_SERL_LEARNER_IP set."
        )
    if not args.learner:
        raise SystemExit("train_rlpd_aic currently expects --learner.")

    config = config_from_args(args)
    train_learner(args, config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AIC learner entry point for the HIL-SERL RLPD/SAC flow."
    )
    parser.add_argument("--learner", action="store_true", help="Run learner loop.")
    parser.add_argument(
        "--actor",
        action="store_true",
        help="Kept for upstream parity; AIC actor is the ROS policy.",
    )
    parser.add_argument(
        "--demo-path",
        action="append",
        default=[],
        help="Demo pickle, directory, or glob. Can be passed multiple times.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Directory for learner checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cta-ratio", type=int)
    parser.add_argument("--training-starts", type=int)
    parser.add_argument("--replay-buffer-capacity", type=int)
    parser.add_argument("--steps-per-update", type=int)
    parser.add_argument("--checkpoint-period", type=int)
    parser.add_argument("--log-period", type=int)
    parser.add_argument("--buffer-period", type=int)
    parser.add_argument("--random-steps", type=int)
    parser.add_argument("--discount", type=float)
    parser.add_argument(
        "--demo-terminal-reward",
        action="store_true",
        help=(
            "Relabel the last transition of each demo pickle as a successful "
            "sparse-reward transition. This matches upstream demo assumptions, "
            "but is disabled by default for AIC because insertion success is "
            "reported by /scoring/insertion_event after the plug remains "
            "inserted long enough."
        ),
    )
    parser.add_argument(
        "--no-demo-terminal-reward",
        action="store_true",
        help=(
            "Deprecated compatibility flag. Demo terminal relabeling is already "
            "disabled unless --demo-terminal-reward is passed."
        ),
    )
    parser.add_argument(
        "--encoder-type",
        choices=("resnet", "resnet-pretrained"),
        help="Visual encoder architecture. resnet-pretrained matches upstream defaults.",
    )
    pretrained_group = parser.add_mutually_exclusive_group()
    pretrained_group.add_argument(
        "--load-pretrained-encoder",
        action="store_true",
        help=(
            "Load upstream resnet10_params.pkl into the visual encoder. "
            "Disabled by default because the upstream pickle can be "
            "incompatible with newer JAX versions."
        ),
    )
    pretrained_group.add_argument(
        "--skip-pretrained-encoder-load",
        action="store_true",
        help=(
            "Keep the pretrained encoder architecture but do not load "
            "resnet10_params.pkl. Useful when old JAX pickles are incompatible."
        ),
    )
    parser.add_argument(
        "--image-keys",
        nargs="+",
        help="Observation image keys used by the policy.",
    )
    parser.add_argument("--port", type=int, default=5588)
    parser.add_argument("--broadcast-port", type=int, default=5589)
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging. Disabled by default.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Pass debug=True to the upstream wandb logger.",
    )
    parser.add_argument(
        "--offline-demo-only",
        action="store_true",
        help=(
            "Smoke/train without online actor data by sampling both halves from "
            "the demo buffer. This is not the normal RLPD mode."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Initialize env, agent, and buffers, then exit before training.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not restore an existing checkpoint under checkpoint-path.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> CableInsertionTrainConfig:
    config = CableInsertionTrainConfig()
    overrides = {}
    for arg_name, field_name in (
        ("max_steps", "max_steps"),
        ("batch_size", "batch_size"),
        ("cta_ratio", "cta_ratio"),
        ("training_starts", "training_starts"),
        ("replay_buffer_capacity", "replay_buffer_capacity"),
        ("steps_per_update", "steps_per_update"),
        ("checkpoint_period", "checkpoint_period"),
        ("log_period", "log_period"),
        ("buffer_period", "buffer_period"),
        ("random_steps", "random_steps"),
        ("discount", "discount"),
        ("encoder_type", "encoder_type"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    if args.image_keys:
        overrides["image_keys"] = tuple(args.image_keys)
    if args.load_pretrained_encoder:
        overrides["load_pretrained_encoder"] = True
    elif args.skip_pretrained_encoder_load:
        overrides["load_pretrained_encoder"] = False
    return replace(config, **overrides)


def train_learner(args: argparse.Namespace, config: CableInsertionTrainConfig) -> None:
    devices = jax.local_devices()
    from flax.training import checkpoints

    sharding = make_sharding(devices)
    if config.batch_size % 2 != 0:
        raise ValueError(
            f"batch_size={config.batch_size} must be even for 50/50 "
            "online/demo RLPD sampling."
        )
    if config.batch_size % len(devices) != 0:
        raise ValueError(
            f"batch_size={config.batch_size} must be divisible by "
            f"num_devices={len(devices)}"
        )

    env = FakeAICEnv(config)
    agent = make_agent(config, env, args.seed)
    agent = put_tree_on_device(jax.tree_util.tree_map(jnp.asarray, agent), sharding)

    args.checkpoint_path.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if not args.no_resume:
        latest_checkpoint = checkpoints.latest_checkpoint(
            str(args.checkpoint_path.resolve())
        )
        if latest_checkpoint is not None:
            restored_state = checkpoints.restore_checkpoint(
                str(args.checkpoint_path.resolve()),
                agent.state,
            )
            agent = agent.replace(state=restored_state)
            start_step = checkpoint_step(latest_checkpoint) + 1
            print_green(f"Loaded checkpoint {latest_checkpoint}")

    replay_buffer = make_replay_buffer(config, env)
    demo_buffer = make_replay_buffer(config, env)
    demo_paths = expand_demo_paths(args.demo_path)
    if not demo_paths:
        raise FileNotFoundError(
            "No demo pickle found. Pass --demo-path data/demos or one or more .pkl files."
        )
    inserted, offline_demo_history = load_demo_transitions(
        demo_paths,
        demo_buffer,
        spec=make_cable_insertion_observation_spec(config),
        action_dim=config.action_dim,
        terminal_reward=args.demo_terminal_reward,
    )
    print_green(f"Loaded {inserted} demo transitions from {len(demo_paths)} file(s).")
    print_green(f"Demo buffer size: {len(demo_buffer)}")
    if args.demo_terminal_reward:
        print_green("Demo terminal reward relabeling is enabled.")
    else:
        print_green("Demo terminal reward relabeling is disabled.")
    if not args.no_resume:
        replay_history = restore_saved_transitions(
            args.checkpoint_path,
            "buffer",
            replay_buffer,
            spec=make_cable_insertion_observation_spec(config),
            action_dim=config.action_dim,
        )
        demo_history = offline_demo_history + restore_saved_transitions(
            args.checkpoint_path,
            "demo_buffer",
            demo_buffer,
            spec=make_cable_insertion_observation_spec(config),
            action_dim=config.action_dim,
        )
    else:
        replay_history = []
        demo_history = offline_demo_history
    write_cumulative_transitions(args.checkpoint_path, "demo_buffer", demo_history)

    if args.dry_run:
        print_green("Dry run complete. Exiting before learner loop.")
        return

    wandb_logger = None
    if args.wandb:
        wandb_logger = make_aic_wandb_logger(
            project="aic-serl",
            description="cable_insertion_rlpd",
            debug=args.debug,
        )

    rng = jax.random.PRNGKey(args.seed)
    if sharding is not None:
        rng = jax.device_put(rng, device=sharding.replicate())
    learner_loop(
        args=args,
        config=config,
        start_step=start_step,
        rng=rng,
        sharding=sharding,
        agent=agent,
        replay_buffer=replay_buffer,
        demo_buffer=demo_buffer,
        replay_history=replay_history,
        demo_history=demo_history,
        wandb_logger=wandb_logger,
    )


def make_agent(config: CableInsertionTrainConfig, env: FakeAICEnv, seed: int):
    if config.setup_mode != "single-arm-fixed-gripper":
        raise NotImplementedError(
            f"AIC currently wires the fixed-gripper SAC agent only, got "
            f"setup_mode={config.setup_mode!r}."
        )
    return make_sac_pixel_agent_aic(
        seed=seed,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
        discount=config.discount,
        load_pretrained_encoder=config.load_pretrained_encoder,
    )


def make_replay_buffer(config: CableInsertionTrainConfig, env: FakeAICEnv):
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

    return MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        env.action_space,
        capacity=config.replay_buffer_capacity,
        image_keys=config.image_keys,
    )


def make_sac_pixel_agent_aic(
    *,
    seed: int,
    sample_obs,
    sample_action,
    image_keys,
    encoder_type: str,
    discount: float,
    load_pretrained_encoder: bool,
):
    from functools import partial

    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.common.encoding import EncodingWrapper
    from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.networks.mlp import MLP
    from serl_launcher.utils.launcher import make_batch_augmentation_func
    from serl_launcher.vision.resnet_v1 import (
        PreTrainedResNetEncoder,
        resnetv1_configs,
    )

    use_pretrained_arch = (
        encoder_type == "resnet-pretrained" and load_pretrained_encoder
    )
    if encoder_type not in {"resnet", "resnet-pretrained"}:
        raise NotImplementedError(f"Unknown encoder type: {encoder_type}")

    if use_pretrained_arch:
        pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
            pre_pooling=True,
            name="pretrained_encoder",
        )
        encoders = {
            image_key: PreTrainedResNetEncoder(
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
                pretrained_encoder=pretrained_encoder,
                name=f"encoder_{image_key}",
            )
            for image_key in image_keys
        }
    else:
        encoders = {
            image_key: AICTrainableResNetEncoder(
                encoder=resnetv1_configs["resnetv1-10"](
                    pooling_method="spatial_learned_embeddings",
                    num_spatial_blocks=8,
                    bottleneck_dim=256,
                    pre_pooling=False,
                    name=f"encoder_{image_key}",
                )
            )
            for image_key in image_keys
        }

    encoder_def = EncodingWrapper(
        encoder=encoders,
        use_proprio=True,
        enable_stacking=True,
        image_keys=image_keys,
    )
    encoders = {
        "critic": encoder_def,
        "actor": encoder_def,
    }

    critic_network_kwargs = {
        "activations": nn.tanh,
        "use_layer_norm": True,
        "hidden_dims": [256, 256],
        "activate_final": True,
    }
    policy_network_kwargs = {
        "activations": nn.tanh,
        "use_layer_norm": True,
        "hidden_dims": [256, 256],
        "activate_final": True,
    }

    critic_backbone = partial(MLP, **critic_network_kwargs)
    critic_backbone = ensemblize(critic_backbone, 2)(name="critic_ensemble")
    critic_def = partial(
        Critic,
        encoder=encoders["critic"],
        network=critic_backbone,
    )(name="critic")

    policy_def = Policy(
        encoder=encoders["actor"],
        network=MLP(**policy_network_kwargs),
        action_dim=sample_action.shape[-1],
        tanh_squash_distribution=True,
        std_parameterization="exp",
        std_min=1e-5,
        std_max=5,
        name="actor",
    )

    temperature_def = GeqLagrangeMultiplier(
        init_value=1e-2,
        constraint_shape=(),
        constraint_type="geq",
        name="temperature",
    )

    agent = SACAgent.create(
        jax.random.PRNGKey(seed),
        sample_obs,
        sample_action,
        actor_def=policy_def,
        critic_def=critic_def,
        temperature_def=temperature_def,
        discount=discount,
        backup_entropy=False,
        critic_ensemble_size=2,
        critic_subsample_size=None,
        image_keys=image_keys,
        augmentation_function=make_batch_augmentation_func(image_keys),
    )
    if use_pretrained_arch:
        agent = load_local_resnet10_params(agent, image_keys)
    return agent


def load_local_resnet10_params(agent, image_keys):
    """Load the upstream ResNet-10 weights from the local AIC checkout."""

    weight_path = find_resnet10_params_path()
    encoder_params = load_legacy_jax_pickle(weight_path)

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(encoder_params))
    print_green(
        "Loaded ResNet-10 pretrained encoder weights "
        f"({param_count / 1e6:.2f}M params) from {weight_path}."
    )

    new_params = agent.state.params
    for image_key in image_keys:
        new_encoder_params = new_params["modules_actor"]["encoder"][
            f"encoder_{image_key}"
        ]
        if "pretrained_encoder" in new_encoder_params:
            new_encoder_params = new_encoder_params["pretrained_encoder"]
        for key in new_encoder_params:
            if key in encoder_params:
                new_encoder_params[key] = encoder_params[key]
    return agent.replace(state=agent.state.replace(params=new_params))


def find_resnet10_params_path() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "hil-serl" / "examples" / "experiments" / "resnet10_params.pkl",
        Path.cwd() / "hil-serl" / "examples" / "experiments" / "resnet10_params.pkl",
        Path.home() / ".serl" / "resnet10_params.pkl",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "ResNet-10 pretrained weights were requested, but no local "
        "resnet10_params.pkl was found. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def load_legacy_jax_pickle(path: Path):
    """Load old JAX pickles whose aval state still contains named_shape."""

    from jax._src import array as jax_array

    original_reconstruct_array = jax_array._reconstruct_array

    def reconstruct_array_compat(fun, args, arr_state, aval_state):
        if isinstance(aval_state, dict) and "named_shape" in aval_state:
            aval_state = dict(aval_state)
            aval_state.pop("named_shape", None)
        return original_reconstruct_array(fun, args, arr_state, aval_state)

    jax_array._reconstruct_array = reconstruct_array_compat
    try:
        with path.open("rb") as f:
            return pkl.load(f)
    finally:
        jax_array._reconstruct_array = original_reconstruct_array


class AICTrainableResNetEncoder(nn.Module):
    """Adapter that lets upstream EncodingWrapper call trainable ResNet with encode=."""

    encoder: nn.Module

    def __call__(self, observations, *, train: bool = True, encode: bool = True):
        if not encode:
            return observations
        return self.encoder(observations, train=train)


def make_sharding(devices):
    if len(devices) <= 1:
        return None
    positional_sharding = getattr(jax.sharding, "PositionalSharding", None)
    if positional_sharding is None:
        raise RuntimeError(
            "This JAX version does not expose PositionalSharding. "
            "Run AIC RLPD learner on one device, or pin a JAX version that "
            "matches upstream HIL-SERL's multi-device code."
        )
    return positional_sharding(devices)


def put_tree_on_device(tree, sharding):
    if sharding is None:
        return jax.device_put(tree)
    return jax.device_put(tree, sharding.replicate())


def learner_loop(
    *,
    args: argparse.Namespace,
    config: CableInsertionTrainConfig,
    start_step: int,
    rng,
    sharding,
    agent,
    replay_buffer,
    demo_buffer,
    replay_history: list[dict[str, Any]],
    demo_history: list[dict[str, Any]],
    wandb_logger,
) -> None:
    from agentlace.trainer import TrainerServer
    from serl_launcher.utils.launcher import make_trainer_config

    step_holder = {"step": start_step}
    received_transitions: dict[str, list[dict[str, Any]]] = {
        "actor_env": [],
        "actor_env_intvn": [],
    }

    def stats_callback(request_type: str, payload: dict) -> dict:
        if request_type != "send-stats":
            return {}
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step_holder["step"])
        return {}

    def data_callback(store_name: str, payload: dict) -> None:
        if store_name not in received_transitions:
            return
        transitions = payload.get("data", [])
        if transitions:
            received_transitions[store_name].extend(copy.deepcopy(transitions))

    trainer_config = make_trainer_config(
        port_number=args.port,
        broadcast_port=args.broadcast_port,
    )
    server = TrainerServer(
        trainer_config,
        data_callback=data_callback,
        request_callback=stats_callback,
    )
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)
    print_green(
        f"Learner server listening on ports {args.port}/{args.broadcast_port}."
    )

    if not args.offline_demo_only:
        wait_for_online_data(replay_buffer, config.training_starts)

    server.publish_network(agent.state.params)
    print_green("Published initial network parameters to actor.")

    iterator_device = sharding.replicate() if sharding is not None else None
    replay_source = demo_buffer if args.offline_demo_only else replay_buffer
    replay_iterator = replay_source.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=iterator_device,
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size // 2,
            "pack_obs_and_next_obs": True,
        },
        device=iterator_device,
    )

    critic_networks = frozenset({"critic"})
    all_networks = frozenset({"critic", "actor", "temperature"})
    timer = Timer()

    for step in tqdm.tqdm(
        range(start_step, config.max_steps),
        dynamic_ncols=True,
        desc="aic-rlpd-learner",
    ):
        step_holder["step"] = step
        for _ in range(max(config.cta_ratio - 1, 0)):
            with timer.context("sample_replay_buffer"):
                batch = concat_batches(
                    next(replay_iterator),
                    next(demo_iterator),
                    axis=0,
                )
            with timer.context("train_critics"):
                agent, _critic_info = agent.update(
                    batch,
                    networks_to_update=critic_networks,
                )

        with timer.context("train"):
            batch = concat_batches(
                next(replay_iterator),
                next(demo_iterator),
                axis=0,
            )
            agent, update_info = agent.update(
                batch,
                networks_to_update=all_networks,
            )

        if step > 0 and step % config.steps_per_update == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if step % config.log_period == 0:
            log_payload = {
                "learner": {
                    "demo_buffer_size": len(demo_buffer),
                    "replay_buffer_size": len(replay_buffer),
                    "timer": timer.get_average_times(),
                }
            }
            if wandb_logger is not None:
                wandb_logger.log(update_info, step=step)
                wandb_logger.log(log_payload, step=step)
            else:
                print(
                    f"step={step} replay={len(replay_buffer)} "
                    f"demo={len(demo_buffer)}"
                )

        if config.buffer_period > 0 and step > 0 and step % config.buffer_period == 0:
            received_transitions["actor_env"] = save_pending_transitions(
                args.checkpoint_path,
                "buffer",
                step,
                received_transitions["actor_env"],
                all_transitions=replay_history,
            )
            received_transitions["actor_env_intvn"] = save_pending_transitions(
                args.checkpoint_path,
                "demo_buffer",
                step,
                received_transitions["actor_env_intvn"],
                all_transitions=demo_history,
            )

        if (
            step > 0
            and config.checkpoint_period > 0
            and step % config.checkpoint_period == 0
        ):
            save_checkpoint(args.checkpoint_path, agent, step)

    final_step = max(config.max_steps - 1, start_step)
    if config.buffer_period > 0:
        save_pending_transitions(
            args.checkpoint_path,
            "buffer",
            final_step,
            received_transitions["actor_env"],
            all_transitions=replay_history,
        )
        save_pending_transitions(
            args.checkpoint_path,
            "demo_buffer",
            final_step,
            received_transitions["actor_env_intvn"],
            all_transitions=demo_history,
        )
    save_checkpoint(args.checkpoint_path, agent, final_step)


def wait_for_online_data(replay_buffer, training_starts: int) -> None:
    if training_starts <= 0:
        return
    pbar = tqdm.tqdm(
        total=training_starts,
        initial=len(replay_buffer),
        desc="Filling online replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1.0)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()


def make_aic_wandb_logger(
    *,
    project: str,
    description: str,
    debug: bool = False,
):
    import uuid

    from serl_launcher.common.wandb import WandBLogger

    wandb_config = WandBLogger.get_default_config()
    wandb_config.update(
        {
            "project": project,
            "exp_descriptor": description,
            "unique_identifier": uuid.uuid4().hex[:8],
            "tag": description,
        }
    )
    logger = WandBLogger(
        wandb_config=wandb_config,
        variant={},
        wandb_output_dir=str(Path.cwd()),
        debug=debug,
    )
    register_wandb_sync_dir_simplifier(logger)
    return logger


def register_wandb_sync_dir_simplifier(logger) -> None:
    """Rename local wandb/run-<time>-<id> folders to wandb/run-<time> on exit."""

    run = getattr(logger, "run", None)
    settings = getattr(run, "_settings", None)
    sync_dir = getattr(settings, "sync_dir", None)
    if not sync_dir:
        return

    source = Path(sync_dir)
    match = re.match(r"^(?P<prefix>.+/run-\d{8}_\d{6})-.+$", str(source))
    if match is None:
        return
    target = Path(match.group("prefix"))

    def simplify() -> None:
        if not source.exists() or source == target:
            return
        if target.exists():
            return
        source.rename(target)
        latest = target.parent / "latest-run"
        try:
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            os.symlink(target.name, latest)
        except OSError:
            pass

    atexit.register(simplify)


def save_checkpoint(checkpoint_path: Path, agent, step: int) -> None:
    from flax.training import checkpoints

    checkpoints.save_checkpoint(
        str(checkpoint_path.resolve()),
        agent.state,
        step=step,
        keep=100,
    )


def restore_saved_transitions(
    checkpoint_path: Path,
    folder_name: str,
    replay_buffer,
    *,
    spec: SerlObservationSpec,
    action_dim: int,
) -> list[dict[str, Any]]:
    buffer_dir = checkpoint_path / folder_name
    if not buffer_dir.exists():
        return []

    restored_transitions: list[dict[str, Any]] = []
    for path in sorted(buffer_dir.glob("transitions_*.pkl")):
        with path.open("rb") as f:
            transitions = pkl.load(f)
        if not isinstance(transitions, list):
            raise ValueError(f"Expected list of transitions in {path}")
        for transition in transitions:
            replay_buffer.insert(
                normalize_transition(transition, spec, action_dim=action_dim)
            )
            restored_transitions.append(copy.deepcopy(transition))
    if restored_transitions:
        print_green(
            f"Restored {len(restored_transitions)} transition(s) "
            f"from {buffer_dir} into {folder_name}."
        )
    return restored_transitions


def save_pending_transitions(
    checkpoint_path: Path,
    folder_name: str,
    step: int,
    pending_transitions: list[dict[str, Any]],
    *,
    all_transitions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if not pending_transitions:
        return pending_transitions

    buffer_dir = checkpoint_path / folder_name
    buffer_dir.mkdir(parents=True, exist_ok=True)
    data_source = data_source_for_folder(folder_name)
    transitions_to_save = [
        mark_transition_data_source(transition, data_source=data_source)
        for transition in pending_transitions
    ]
    path = buffer_dir / f"transitions_{step}.pkl"
    with path.open("wb") as f:
        pkl.dump(transitions_to_save, f)
    print_green(f"Saved {len(pending_transitions)} transition(s) to {path}.")

    if all_transitions is not None:
        all_transitions.extend(copy.deepcopy(transitions_to_save))
        write_cumulative_transitions(checkpoint_path, folder_name, all_transitions)
    return []


def write_cumulative_transitions(
    checkpoint_path: Path,
    folder_name: str,
    all_transitions: list[dict[str, Any]],
) -> None:
    if not all_transitions:
        return
    buffer_dir = checkpoint_path / folder_name
    buffer_dir.mkdir(parents=True, exist_ok=True)
    all_path = buffer_dir / "all.pkl"
    with all_path.open("wb") as f:
        pkl.dump(all_transitions, f)
    print_green(
        f"Saved cumulative {len(all_transitions)} transition(s) to {all_path}."
    )


def data_source_for_folder(folder_name: str) -> str:
    if folder_name == "demo_buffer":
        return "online_intervention"
    if folder_name == "buffer":
        return "online_replay"
    return folder_name


def mark_transition_data_source(
    transition: dict[str, Any],
    *,
    data_source: str,
    source_path: Path | None = None,
    source_transition_index: int | None = None,
    terminal_success: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    result = copy.deepcopy(transition)
    infos = result.get("infos", {})
    if not isinstance(infos, dict):
        infos = {"original_infos": infos}
    else:
        infos = copy.deepcopy(infos)
    if overwrite or "data_source" not in infos:
        infos["data_source"] = data_source
    if source_path is not None:
        infos["source_path"] = str(source_path)
    if source_transition_index is not None:
        infos["source_transition_index"] = int(source_transition_index)
    result["infos"] = infos
    if terminal_success:
        result["rewards"] = 1.0
        result["dones"] = True
        result["masks"] = np.float32(0.0)
    return result


def expand_demo_paths(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        matches = glob.glob(item)
        candidates = matches if matches else [item]
        for candidate in candidates:
            path = Path(candidate).expanduser()
            if path.is_dir():
                paths.extend(sorted(path.glob("*.pkl")))
            elif path.is_file():
                paths.append(path)
    unique = {path.resolve(): path for path in paths}
    return [unique[key] for key in sorted(unique)]


def load_demo_transitions(
    paths: list[Path],
    replay_buffer,
    *,
    spec: SerlObservationSpec,
    action_dim: int,
    terminal_reward: bool = False,
) -> tuple[int, list[dict[str, Any]]]:
    count = 0
    demo_history: list[dict[str, Any]] = []
    for path in paths:
        with path.open("rb") as f:
            transitions = pkl.load(f)
        if not isinstance(transitions, list):
            raise ValueError(f"Expected list of transitions in {path}")
        for transition_index, transition in enumerate(transitions):
            is_last = transition_index == len(transitions) - 1
            terminal_success = terminal_reward and is_last
            replay_buffer.insert(
                normalize_transition(
                    transition,
                    spec,
                    action_dim=action_dim,
                    terminal_success=terminal_success,
                )
            )
            demo_history.append(
                mark_transition_data_source(
                    transition,
                    data_source="offline_demo",
                    source_path=path,
                    source_transition_index=transition_index,
                    terminal_success=terminal_success,
                    overwrite=True,
                )
            )
            count += 1
    return count, demo_history


def normalize_transition(
    transition: dict[str, Any],
    spec: SerlObservationSpec,
    *,
    action_dim: int,
    terminal_success: bool = False,
) -> dict[str, Any]:
    done = bool(transition.get("dones", False) or terminal_success)
    masks = np.float32(
        0.0 if terminal_success else transition.get("masks", 1.0 - float(done))
    )
    reward = np.float32(1.0 if terminal_success else transition.get("rewards", 0.0))
    return {
        "observations": normalize_observation(transition["observations"], spec),
        "actions": normalize_action(transition["actions"], action_dim),
        "next_observations": normalize_observation(
            transition["next_observations"],
            spec,
        ),
        "rewards": reward,
        "masks": np.float32(masks),
        "dones": done,
    }


def normalize_action(action: Any, action_dim: int) -> np.ndarray:
    array = np.asarray(action, dtype=np.float32).reshape(-1)
    if array.shape[0] == action_dim:
        return array
    if array.shape[0] > action_dim:
        # Allows reusing older 6D demo/buffer pickles after switching AIC to xyz actions.
        return array[:action_dim]
    raise ValueError(
        f"Expected action dim at least {action_dim}, got {array.shape[0]}."
    )


def normalize_observation(obs: dict[str, Any], spec: SerlObservationSpec) -> dict:
    obs = copy.deepcopy(obs)
    if "images" in obs:
        images = obs["images"]
        state = obs["state"]
        if isinstance(state, dict):
            state_array = np.concatenate(
                [normalize_state_field(key, state[key]) for key in spec.state_keys],
                dtype=np.float32,
            )
        else:
            state_array = normalize_flat_state(state, spec)
        flat = {"state": state_array}
        flat.update(
            {
                key: np.asarray(images[key], dtype=np.uint8)
                for key in spec.image_keys
            }
        )
    else:
        flat = {
            "state": normalize_flat_state(obs["state"], spec),
            **{
                key: np.asarray(obs[key], dtype=np.uint8)
                for key in spec.image_keys
                if key in obs
            },
        }

    missing = [key for key in ("state", *spec.image_keys) if key not in flat]
    if missing:
        raise KeyError(f"Observation is missing required key(s): {missing}")
    return add_obs_horizon(flat)


def normalize_state_field(key: str, value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if key == "tcp_pose" and array.shape[0] == 7:
        return np.concatenate(
            [
                array[:3],
                np.asarray(quat_to_euler_xyz(array[3:7]), dtype=np.float32),
            ],
            dtype=np.float32,
        )
    return array


def normalize_flat_state(state: Any, spec: SerlObservationSpec) -> np.ndarray:
    array = np.asarray(state, dtype=np.float32).reshape(-1)
    if array.shape[0] == spec.state_dim:
        return array
    if array.shape[0] == 31 and spec.state_keys == (
        "tcp_pose",
        "tcp_vel",
        "tcp_force",
        "tcp_torque",
    ):
        return np.concatenate(
            [
                array[:3],
                np.asarray(quat_to_euler_xyz(array[3:7]), dtype=np.float32),
                array[7:13],
                array[13:16],
                array[16:19],
            ],
            dtype=np.float32,
        )
    raise ValueError(
        f"Expected flat state dim {spec.state_dim}, got {array.shape[0]}."
    )


def quat_to_euler_xyz(quat: Any) -> tuple[float, float, float]:
    x, y, z, w = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 0.0:
        return 0.0, 0.0, 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return float(roll), float(pitch), float(yaw)


def checkpoint_step(path: str | Path) -> int:
    name = Path(path).name
    if name.startswith("checkpoint_"):
        return int(name[len("checkpoint_"):])
    return 0


def print_green(message: str) -> None:
    print(f"\033[92m {message}\033[00m")


if __name__ == "__main__":
    main()
