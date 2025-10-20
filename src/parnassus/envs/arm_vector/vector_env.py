from __future__ import annotations

from typing import Iterable, Optional, Sequence
from gymnasium.vector.sync_vector_env import SyncVectorEnv

from parnassus.envs.arm.config import GymEnvConfig
from parnassus.envs.arm.gym_env import GymEnv


class VectorGymEnv(SyncVectorEnv):
    """A simple vectorized wrapper around the single-arm :class:`GymEnv`.

    The implementation reuses the underlying single-environment logic while exposing
    the standard Gymnasium vector API to enable batched rollouts for RL training.
    """

    def __init__(
        self,
        num_envs: int,
        config: Optional[GymEnvConfig] = None,
        seeds: Optional[Sequence[Optional[int]]] = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")

        self._base_config = config

        if seeds is not None:
            if len(seeds) != num_envs:
                raise ValueError("Length of seeds must match num_envs")
            self._initial_seeds = list(seeds)
        else:
            self._initial_seeds = None

        env_fns = [self._make_env_factory() for _ in range(num_envs)]
        super().__init__(env_fns)

    def _make_env_factory(self):
        def _factory():
            return GymEnv(config=self._base_config)

        return _factory

    def reset(
        self,
        *,
        seed: Optional[Iterable[Optional[int]]] = None,
        options: Optional[Iterable[Optional[dict]]] = None,
    ):
        if seed is None and self._initial_seeds is not None:
            seed = self._initial_seeds
            self._initial_seeds = None

        return super().reset(seed=seed, options=options)
