import logging
import uuid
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
        config_path: Path,
    ):
        """初始化服务

        Args:
            config_path: 配置文件路径，必须传入
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)
        # 计算初始配置文件哈希
        with open(self.config_path, "rb") as f:
            self.config_hash = md5(f.read()).hexdigest()
        logger.info(f"ArmEnvServicer initialized with config from: {config_path}")

    def _load_config(self, config_path: Path):
        """加载配置文件

        Args:
            config_path: 配置文件路径，必须存在

        Returns:
            加载的配置对象
        """
        # 创建基础配置
        base_config = OmegaConf.structured(GymEnvConfig)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file {config_path} not found")
        # 从文件加载配置
        logger.info(f"Loading configuration from: {config_path}")
        yaml_config = OmegaConf.load(str(config_path))
        # 与默认配置合并
        config = OmegaConf.merge(base_config, yaml_config)
        return config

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
        session_id = uuid.uuid4().hex
        logger.info(f"[{session_id}] StreamEnv session started")
        env = None
        num_envs = None
        try:
            for request in request_iterator:
                if request.HasField("reset"):
                    env, num_envs, reply = self._handle_reset(
                        request.reset, env, num_envs, session_id
                    )
                    yield reply
                elif request.HasField("step"):
                    yield self._handle_step(request.step, env, session_id)
                elif request.HasField("close"):
                    env, num_envs, reply = self._handle_close(env, session_id)
                    yield reply
                    break
                else:
                    logger.warning(f"[{session_id}] Unknown request type received")
        except Exception as exc:  # pragma: no cover - gRPC will surface the error
            logger.exception(f"[{session_id}] Error in StreamEnv")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Internal server error: {exc}")
        finally:
            if env is not None:
                try:
                    env.close()
                    logger.info(f"[{session_id}] Environment closed (cleanup)")
                except Exception:  # pragma: no cover - best effort cleanup
                    logger.exception(
                        f"[{session_id}] Error closing environment during cleanup"
                    )
            logger.info(f"[{session_id}] StreamEnv session ended")

    def _handle_reset(
        self,
        reset_request: pb2.Reset,
        env,
        num_envs: Optional[int],
        session_id: str,
    ):
        """处理reset请求"""
        try:
            with open(self.config_path, "rb") as f:
                current_hash = md5(f.read()).hexdigest()
            if current_hash != self.config_hash:
                logger.info(
                    f"[{session_id}] Configuration file changed, reloading config."
                )
                self.config = self._load_config(self.config_path)
                self.config_hash = current_hash
                if env is not None:
                    env.close()
                    env = None
                    num_envs = None
                    logger.info(f"[{session_id}] Environment closed for reload")

            seed_list = list(reset_request.seed)
            requested_num_envs = len(seed_list) if seed_list else 1

            if env is None or num_envs != requested_num_envs:
                if env is not None:
                    env.close()
                env = self._make_env(num_envs=requested_num_envs)
                num_envs = requested_num_envs
                vectorized = requested_num_envs > 1
                logger.info(
                    f"[{session_id}] Environment created with loaded configuration "
                    f"(vectorized={vectorized}, num_envs={requested_num_envs})"
                )

            if not seed_list:
                seed_arg: Union[int, Sequence[int], None] = None
            elif requested_num_envs == 1:
                seed_arg = seed_list[0]
            else:
                seed_arg = seed_list

            obs, info = env.reset(seed=seed_arg)
            logger.info(
                f"[{session_id}] Environment reset with observation shape: {obs.shape}"
            )

            return (
                env,
                num_envs,
                pb2.EnvReply(reset=pb2.ResetReply(observation=numpy_to_tensor(obs))),
            )
        except Exception as exc:
            logger.exception(f"[{session_id}] Error in reset")
            raise

    def _handle_step(
        self, step_request: pb2.Step, env, session_id: str
    ) -> pb2.EnvReply:
        """处理step请求"""
        try:
            if env is None:
                raise RuntimeError("Environment not initialized. Call reset first.")

            action = tensor_to_numpy(step_request.action)
            obs, reward, terminated, truncated, info = env.step(action)

            logger.debug(
                f"[{session_id}] Step executed: obs_shape={obs.shape}, reward={reward}, "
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
                logger.debug(
                    f"[{session_id}] Failed to serialise info dict; sending empty Struct"
                )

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
            logger.exception(f"[{session_id}] Error in step")
            raise

    def _handle_close(self, env, session_id: str):
        """处理close请求"""
        try:
            if env is not None:
                env.close()
                logger.info(f"[{session_id}] Environment closed")

            return None, None, pb2.EnvReply(close=pb2.CloseReply())
        except Exception as exc:
            logger.exception(f"[{session_id}] Error in close")
            raise
