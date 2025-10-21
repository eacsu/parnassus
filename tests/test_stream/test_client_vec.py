#!/usr/bin/env python3
"""
按步交互的 ArmEnv 测试客户端（类封装版）

特性：
- 将按需发送/按步接收的逻辑封装为一个类 TestStreamClient，提供清晰的 API：connect(), reset(), step(), close(), shutdown()。
- 内部使用阻塞队列作为请求源，并通过同一线程的 next(responses) 保证“一步一收”的交互模型。
- 兼容不同实现中 reward/terminated/truncated 是 tensor 或标量的情况。
- 提供上下文管理器支持（with TestStreamClient(...) as c: ...）。

注意：该客户端仍假设服务器会在收到每个请求后返回对应 reply。如果服务器在某步不返回，next(responses) 将阻塞直到超时或服务端响应。
"""
from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np

from parnassus.clients.arm_stream.client import StreamClient
from tqdm import trange


def _to_numpy(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value)


def run_vector_client(
    address: str,
    num_envs: int,
    rollout_steps: int,
    seed_sequence: Sequence[int] | None,
) -> None:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("test_stream_client_vec")

    seeds = seed_sequence or [42 + i for i in range(num_envs)]

    with StreamClient(address) as client:
        obs = client.reset(seed=seeds)
        obs_arr = _to_numpy(obs)
        logger.info("Reset observation shape: %s", getattr(obs_arr, "shape", None))

        for step_idx in trange(rollout_steps):
            phase = (step_idx + np.arange(num_envs, dtype=np.float32)) * 0.3
            actions = np.sin(phase).reshape(num_envs, 1).astype(np.float32)
            reply = client.step(actions)

            obs_vec = _to_numpy(reply["observation"])
            rew_vec = _to_numpy(reply["reward"])
            term_vec = _to_numpy(reply["terminated"])
            trunc_vec = _to_numpy(reply["truncated"])

            logger.info(
                (
                    "Step %d: obs_shape=%s reward=%s terminated=%s truncated=%s"
                ),
                step_idx + 1,
                getattr(obs_vec, "shape", None),
                rew_vec.tolist() if isinstance(rew_vec, np.ndarray) else rew_vec,
                term_vec.tolist() if isinstance(term_vec, np.ndarray) else term_vec,
                trunc_vec.tolist() if isinstance(trunc_vec, np.ndarray) else trunc_vec,
            )

        client.close()


# ------------------------ 脚本直接运行示例 ------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vector ArmEnv stream client demo")
    parser.add_argument(
        "--address",
        default="localhost:50051",
        help="Target gRPC server address",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=16,
        help="Number of vectorized environments expected on the server",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of rollout steps to execute",
    )
    args = parser.parse_args()

    run_vector_client(
        address=args.address,
        num_envs=args.num_envs,
        rollout_steps=args.steps,
        seed_sequence=[100 + i for i in range(args.num_envs)],
    )
