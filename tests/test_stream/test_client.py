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

import logging

import numpy as np

from parnassus.clients.arm_stream.client import StreamClient

# ------------------------ 脚本直接运行示例 ------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("test_stream_client_class")

    with StreamClient("localhost:50051", logger=logger) as client:
        # connect() 会在 __enter__ 中被调用
        obs = client.reset(seed=42)
        logger.info("Reset observation: %s", obs)

        for i in range(5):
            action = np.array([np.sin(i * 0.5)], dtype=np.float32)
            reply = client.step(action)
            logger.info(
                "Step %d reply: obs=%s reward=%s terminated=%s truncated=%s",
                i + 1,
                reply["observation"],
                reply["reward"],
                reply["terminated"],
                reply["truncated"],
            )

        client.close()
