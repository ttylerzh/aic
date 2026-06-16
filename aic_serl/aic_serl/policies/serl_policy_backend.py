from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np

from aic_serl.configs import CableInsertionTrainConfig
from aic_serl.envs import FakeAICEnv


@dataclass
class HilSerlPolicyBackend:
    """SERL agent, checkpoint, and learner-client boundary for AIC policies."""

    checkpoint_path: Path | None = None
    learner_ip: str | None = None
    seed: int = 42
    action_dim: int = 3
    encoder_type: str = "resnet-pretrained"
    load_pretrained_encoder: bool = True
    discount: float = 0.97
    argmax: bool = False
    port: int = 5588
    broadcast_port: int = 5589
    wait_for_server: bool = False
    timeout_ms: int = 3000
    push_every: int = 1
    random_steps: int = 0
    agent: Any = None
    client: Any = None
    data_store: Any = None
    intervention_data_store: Any = None
    checkpoint_loaded: bool = False
    learner_connected: bool = False
    _rng: Any = None
    _insert_count: int = 0
    _sample_count: int = 0
    _network_update_count: int = 0
    _logger: Any = None

    @classmethod
    def from_environment(cls, *, action_dim: int = 3) -> "HilSerlPolicyBackend":
        checkpoint = (
            os.environ.get("AIC_SERL_CHECKPOINT_PATH")
            or os.environ.get("AIC_SERL_CHECKPOINT")
        )
        learner_ip = os.environ.get("AIC_SERL_LEARNER_IP")
        return cls(
            checkpoint_path=Path(checkpoint).expanduser() if checkpoint else None,
            learner_ip=learner_ip or None,
            seed=_env_int("AIC_SERL_SEED", 42),
            action_dim=action_dim,
            encoder_type=os.environ.get(
                "AIC_SERL_ENCODER_TYPE",
                "resnet-pretrained",
            ),
            load_pretrained_encoder=not _env_bool(
                "AIC_SERL_SKIP_PRETRAINED_ENCODER_LOAD",
                False,
            ),
            discount=_env_float("AIC_SERL_DISCOUNT", 0.97),
            argmax=_env_bool("AIC_SERL_ARGMAX", False),
            port=_env_int("AIC_SERL_PORT", 5588),
            broadcast_port=_env_int("AIC_SERL_BROADCAST_PORT", 5589),
            wait_for_server=_env_bool("AIC_SERL_WAIT_FOR_LEARNER", False),
            timeout_ms=_env_int("AIC_SERL_TIMEOUT_MS", 3000),
            push_every=max(_env_int("AIC_SERL_PUSH_EVERY", 1), 1),
            random_steps=max(_env_int("AIC_SERL_RANDOM_STEPS", 0), 0),
        )

    def load(self, logger=None) -> None:
        self._logger = logger
        if self.checkpoint_path is None and self.learner_ip is None:
            self._log(
                logger,
                "No AIC_SERL_CHECKPOINT_PATH or AIC_SERL_LEARNER_IP set; "
                "using zero-action smoke policy.",
            )
            return

        if self._initialize_agent(logger):
            self._restore_checkpoint(logger)
        self._connect_learner(logger)

    def sample_action(self, obs: dict) -> np.ndarray:
        if self._sample_count < self.random_steps:
            self._sample_count += 1
            return np.random.uniform(
                low=-1.0,
                high=1.0,
                size=(self.action_dim,),
            ).astype(np.float32)

        if self.agent is None:
            self._sample_count += 1
            return np.zeros(self.action_dim, dtype=np.float32)

        import jax

        self._rng, key = jax.random.split(self._rng)
        action = self.agent.sample_actions(
            observations=jax.device_put(obs),
            seed=key,
            argmax=self.argmax,
        )
        self._sample_count += 1
        return np.asarray(jax.device_get(action), dtype=np.float32).reshape(-1)

    def insert_transition(self, transition: dict, *, intervention: bool = False) -> None:
        if self.client is None or self.data_store is None:
            return
        self.data_store.insert(transition)
        if intervention and self.intervention_data_store is not None:
            self.intervention_data_store.insert(transition)
        self._insert_count += 1
        if self._insert_count % self.push_every == 0:
            self.client.update()

    def send_stats(self, stats: dict) -> None:
        if self.client is None:
            return
        self.client.request("send-stats", stats)

    def _initialize_agent(self, logger=None) -> bool:
        if self.agent is not None:
            return True
        try:
            import jax
            from aic_serl.training.train_rlpd_aic import make_sac_pixel_agent_aic

            if not hasattr(jax, "tree_map"):
                jax.tree_map = jax.tree_util.tree_map

            config = CableInsertionTrainConfig(
                encoder_type=self.encoder_type,
                discount=self.discount,
                load_pretrained_encoder=self.load_pretrained_encoder,
            )
            env = FakeAICEnv(config)
            self.agent = make_sac_pixel_agent_aic(
                seed=self.seed,
                sample_obs=env.observation_space.sample(),
                sample_action=env.action_space.sample(),
                image_keys=config.image_keys,
                encoder_type=config.encoder_type,
                discount=config.discount,
                load_pretrained_encoder=config.load_pretrained_encoder,
            )
            self._rng = jax.random.PRNGKey(self.seed)
        except Exception as exc:
            self._log(
                logger,
                f"Unable to initialize SERL SAC agent: {exc}. "
                "Using zero-action smoke policy.",
            )
            self.agent = None
            return False
        return True

    def _restore_checkpoint(self, logger=None) -> None:
        if self.checkpoint_path is None:
            return
        if not self.checkpoint_path.exists():
            self._log(
                logger,
                f"Checkpoint path does not exist yet: {self.checkpoint_path}.",
            )
            return

        try:
            from flax.training import checkpoints

            checkpoint_dir = self.checkpoint_path
            step = None
            if self.checkpoint_path.is_file():
                checkpoint_dir = self.checkpoint_path.parent
                step = _checkpoint_step(self.checkpoint_path)
            elif checkpoints.latest_checkpoint(str(checkpoint_dir.resolve())) is None:
                self._log(
                    logger,
                    f"No checkpoint found under {self.checkpoint_path}.",
                )
                return
            restored_state = checkpoints.restore_checkpoint(
                str(checkpoint_dir.resolve()),
                target=self.agent.state,
                step=step,
            )
            self.agent = self.agent.replace(state=restored_state)
            self.checkpoint_loaded = restored_state is not None
        except Exception as exc:
            self._log(
                logger,
                f"Unable to restore checkpoint {self.checkpoint_path}: {exc}.",
            )
            return

        if self.checkpoint_loaded:
            self._log(logger, f"Restored HIL-SERL checkpoint: {self.checkpoint_path}")

    def _connect_learner(self, logger=None) -> None:
        if self.learner_ip is None:
            return
        try:
            from agentlace.data.data_store import QueuedDataStore
            from agentlace.trainer import TrainerClient
            from serl_launcher.utils.launcher import make_trainer_config

            self.data_store = QueuedDataStore(50000)
            self.intervention_data_store = QueuedDataStore(50000)
            data_stores = {
                "actor_env": self.data_store,
                "actor_env_intvn": self.intervention_data_store,
            }
            self.client = TrainerClient(
                "actor_env",
                self.learner_ip,
                make_trainer_config(
                    port_number=self.port,
                    broadcast_port=self.broadcast_port,
                ),
                data_stores=data_stores,
                wait_for_server=self.wait_for_server,
                timeout_ms=self.timeout_ms,
            )
            self.client.recv_network_callback(self._update_params)
            self.learner_connected = True
            self._log(
                logger,
                f"Connected HIL-SERL actor to learner at {self.learner_ip}:"
                f"{self.port}.",
            )
        except Exception as exc:
            self._log(
                logger,
                f"Unable to connect to HIL-SERL learner at {self.learner_ip}: "
                f"{exc}. Continuing without online replay upload.",
            )
            self.client = None
            self.data_store = None
            self.intervention_data_store = None
            self.learner_connected = False

    def _update_params(self, params) -> None:
        if self.agent is not None:
            self.agent = self.agent.replace(
                state=self.agent.state.replace(params=params)
            )
            self._network_update_count += 1
            self._log(
                self._logger,
                "Received HIL-SERL learner network update "
                f"#{self._network_update_count} "
                f"(sample_count={self._sample_count}, "
                f"insert_count={self._insert_count}).",
            )

    @staticmethod
    def _log(logger, message: str) -> None:
        if logger is not None and hasattr(logger, "info"):
            logger.info(message)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _checkpoint_step(path: Path) -> int | None:
    name = path.name
    if name.startswith("checkpoint_"):
        return int(name[len("checkpoint_"):])
    return None
