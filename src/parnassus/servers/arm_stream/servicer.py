import logging
from hashlib import md5
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

import grpc
import numpy as np
from google.protobuf import struct_pb2
from omegaconf import OmegaConf

from parnassus.envs.arm.config import GymEnvConfig
from parnassus.envs.arm.gym_env import GymEnv
from parnassus.envs.arm_vector import VectorGymEnv
from parnassus.protos.arm_stream import arm_stream_pb2 as pb2
from parnassus.protos.arm_stream import arm_stream_pb2_grpc as pb2_grpc
from parnassus.utils.tensor import numpy_to_tensor, tensor_to_numpy

logger = logging.getLogger(__name__)


class ArmEnvServicer(pb2_grpc.ArmEnvServicer):
    """ArmEnv gRPC服务实现"""

    def __init__(
        self,
        config_path: Optional[Path] = None,
    ):
        """初始化服务

        Args:
            config_path: 配置文件路径。如果为None，使用默认配置
        """
        self.env = None
        self.num_envs = None
        self.config_path = config_path
        self.config = self._load_config(config_path)
        # 计算初始配置文件哈希
        if self.config_path and self.config_path.exists():
            with open(self.config_path, "rb") as f:
                self.config_hash = md5(f.read()).hexdigest()
        else:
            self.config_hash = None
        logger.info(
            f"ArmEnvServicer initialized with config from: {config_path or 'default'}"
        )

    def _load_config(self, config_path: Optional[Path]):
        """加载配置文件

        Args:
            config_path: 配置文件路径

        Returns:
            加载的配置对象
        """
        # 创建基础配置
        base_config = OmegaConf.structured(GymEnvConfig)
        if config_path is None:
            logger.info("Using default configuration")
            return base_config
        # 从文件加载配置
        if config_path.exists():
            logger.info(f"Loading configuration from: {config_path}")
            yaml_config = OmegaConf.load(str(config_path))
            # 与默认配置合并
            config = OmegaConf.merge(base_config, yaml_config)
            return config
        else:
            logger.warning(
                f"Configuration file {config_path} not found, using default configuration"
            )
            return base_config

    def _make_env(self, num_envs: int):
        """根据环境数量创建单环境或向量化环境

        Args:
            num_envs: 环境数量，1表示单环境，>1表示向量化环境
        """
        if num_envs > 1:
            return VectorGymEnv(num_envs=num_envs, config=self.config)
        return GymEnv(config=self.config)

    def StreamEnv(
        self,
        request_iterator: Iterable[pb2.EnvRequest],
        context: grpc.ServicerContext,
    ) -> Iterator[pb2.EnvReply]:
        """处理双向流请求"""
        logger.info("StreamEnv method called")

        try:
            for request in request_iterator:
                if request.HasField("reset"):
                    yield self._handle_reset(request.reset)
                elif request.HasField("step"):
                    yield self._handle_step(request.step)
                elif request.HasField("close"):
                    yield self._handle_close()
                    break
                else:
                    logger.warning("Unknown request type received")
        except Exception as exc:  # pragma: no cover - gRPC will surface the error
            logger.exception("Error in StreamEnv")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Internal server error: {exc}")

    def _handle_reset(self, reset_request: pb2.Reset) -> pb2.EnvReply:
        """处理reset请求"""
        try:
            # 检查配置文件哈希是否改变，只有改变才重载配置
            if self.config_path and self.config_path.exists():
                with open(self.config_path, "rb") as f:
                    current_hash = md5(f.read()).hexdigest()
                if current_hash != self.config_hash:
                    logger.info("Configuration file changed, reloading config.")
                    self.config = self._load_config(self.config_path)
                    self.config_hash = current_hash
                    # 配置改变，需要重新创建环境
                    if self.env is not None:
                        self.env.close()
                        self.env = None
            elif self.config_hash is not None:
                # 之前有配置文件，现在没有，重新加载默认配置
                logger.info(
                    "Configuration file no longer exists, reloading default config."
                )
                self.config = self._load_config(self.config_path)
                self.config_hash = None
                if self.env is not None:
                    self.env.close()
                    self.env = None

            # 从seed数组长度判断环境数量
            seed_list = list(reset_request.seed)
            num_envs = len(seed_list) if seed_list else 1

            # 如果环境不存在或环境数量改变，重新创建环境
            if self.env is None or self.num_envs != num_envs:
                if self.env is not None:
                    self.env.close()
                self.env = self._make_env(num_envs=num_envs)
                self.num_envs = num_envs
                vectorized = num_envs > 1
                logger.info(
                    "Environment created with loaded configuration "
                    f"(vectorized={vectorized}, num_envs={num_envs})"
                )

            # 准备seed参数
            if not seed_list:
                seed_arg = None
            elif num_envs == 1:
                seed_arg = seed_list[0]
            else:
                seed_arg = seed_list

            obs, info = self.env.reset(seed=seed_arg)

            logger.info(f"Environment reset with observation shape: {obs.shape}")

            return pb2.EnvReply(reset=pb2.ResetReply(observation=numpy_to_tensor(obs)))
        except Exception as exc:
            logger.exception("Error in reset")
            raise

    def _handle_step(self, step_request: pb2.Step) -> pb2.EnvReply:
        """处理step请求"""
        try:
            if self.env is None:
                raise RuntimeError("Environment not initialized. Call reset first.")

            # 解析action
            action = tensor_to_numpy(step_request.action)

            # 执行步骤
            obs, reward, terminated, truncated, info = self.env.step(action)

            logger.debug(
                f"Step executed: obs_shape={obs.shape}, reward={reward}, "
                f"terminated={terminated}, truncated={truncated}"
            )

            struct_info = struct_pb2.Struct()
            try:
                struct_info.update(
                    {
                        key: (value.tolist() if hasattr(value, "tolist") else value)
                        for key, value in dict(info).items()
                    }
                )
            except Exception:
                logger.debug("Failed to serialise info dict; sending empty Struct")

            obs_tensor = numpy_to_tensor(np.asarray(obs, dtype=np.float32))
            reward_arr = np.asarray(reward, dtype=np.float32)
            if reward_arr.ndim == 0:
                reward_arr = reward_arr.reshape(1)

            terminated_arr = np.asarray(terminated, dtype=np.bool_)
            if terminated_arr.ndim == 0:
                terminated_arr = terminated_arr.reshape(1)

            truncated_arr = np.asarray(truncated, dtype=np.bool_)
            if truncated_arr.ndim == 0:
                truncated_arr = truncated_arr.reshape(1)

            return pb2.EnvReply(
                step=pb2.StepReply(
                    observation=obs_tensor,
                    reward=numpy_to_tensor(reward_arr),
                    terminated=numpy_to_tensor(terminated_arr),
                    truncated=numpy_to_tensor(truncated_arr),
                    info=struct_info,
                )
            )
        except Exception as exc:
            logger.exception("Error in step")
            raise

    def _handle_close(self) -> pb2.EnvReply:
        """处理close请求"""
        try:
            if self.env is not None:
                self.env.close()
                self.env = None
                logger.info("Environment closed")

            return pb2.EnvReply(close=pb2.CloseReply())
        except Exception as exc:
            logger.exception("Error in close")
            raise
