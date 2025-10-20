"""
GymEnv 使用示例 - 展示如何使用 OmegaConf 配置环境
"""

from pathlib import Path

from omegaconf import OmegaConf

from parnassus.envs.arm.config import GymEnvConfig
from parnassus.envs.arm.gym_env import GymEnv


def example_1_default_config():
    """示例 1: 使用默认配置创建环境"""
    print("=" * 60)
    print("示例 1: 使用默认配置")
    print("=" * 60)
    
    env = GymEnv()
    print(f"环境创建成功")
    print(f"动作空间: {env.action_space}")
    print(f"观测空间: {env.observation_space}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    print(f"最大扭矩: {env.config.control.max_torque}")
    env.close()
    print()


def example_2_dict_config():
    """示例 2: 使用字典配置创建环境"""
    print("=" * 60)
    print("示例 2: 使用字典合并配置")
    print("=" * 60)
    
    # 创建基础配置
    config = OmegaConf.structured(GymEnvConfig)
    
    # 使用字典进行合并
    config_dict = {
        "control": {
            "max_torque": 100.0,  # 增加最大扭矩
        },
        "episode": {
            "max_episode_steps": 5000,  # 增加最大步数
        },
        "physics": {
            "frame_skip": 2,  # 每个动作执行2个物理步骤
        }
    }
    
    config = OmegaConf.merge(config, config_dict)
    
    env = GymEnv(config=config)
    print(f"环境创建成功")
    print(f"最大扭矩: {env.config.control.max_torque}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    print(f"Frame skip: {env.config.physics.frame_skip}")
    env.close()
    print()


def example_3_structured_config():
    """示例 3: 使用 dataclass 配置创建环境"""
    print("=" * 60)
    print("示例 3: 使用 dataclass 配置")
    print("=" * 60)
    
    config = GymEnvConfig()
    config.control.max_torque = 75.0
    config.episode.max_episode_steps = 3000
    config.robot.anchor_position = (0.0, 0.0, 1.5)
    
    # 转换为 OmegaConf 对象
    config = OmegaConf.structured(config)
    
    env = GymEnv(config=config)
    print(f"环境创建成功")
    print(f"最大扭矩: {env.config.control.max_torque}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    print(f"锚点位置: {env.config.robot.anchor_position}")
    env.close()
    print()


def example_4_yaml_config():
    """示例 4: 从 YAML 文件加载配置"""
    print("=" * 60)
    print("示例 4: 从 YAML 文件加载配置")
    print("=" * 60)
    
    config_path = "src/parnassus/presets/gym_env_default.yaml"
    
    if Path(config_path).exists():
        # 在脚本中加载 YAML 配置
        config = OmegaConf.load(config_path)
        # 与默认配置合并
        base_config = OmegaConf.structured(GymEnvConfig)
        config = OmegaConf.merge(base_config, config)
        
        env = GymEnv(config=config)
        print(f"从 {config_path} 加载配置成功")
        print(f"URDF 路径: {env.config.robot.urdf_path}")
        print(f"时间步长: {env.config.physics.time_step}")
        print(f"重力: {env.config.physics.gravity}")
        env.close()
    else:
        print(f"配置文件 {config_path} 不存在")
    print()


def example_5_omegaconf_api():
    """示例 5: 使用 OmegaConf API 修改配置"""
    print("=" * 60)
    print("示例 5: 使用 OmegaConf API 修改配置")
    print("=" * 60)
    
    # 创建默认配置
    config = OmegaConf.structured(GymEnvConfig)
    
    # 使用 OmegaConf.update 修改配置
    OmegaConf.update(config, "control.max_torque", 60.0)
    OmegaConf.update(config, "episode.max_episode_steps", 4000)
    OmegaConf.update(config, "physics.time_step", 0.02)
    
    env = GymEnv(config=config)
    
    print(f"环境创建成功")
    print(f"最大扭矩: {env.config.control.max_torque}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    print(f"时间步长: {env.config.physics.time_step}")
    env.close()
    print()


def example_6_mixed_config():
    """示例 6: 合并多个配置源"""
    print("=" * 60)
    print("示例 6: 合并多个配置源")
    print("=" * 60)
    
    # 基础配置
    base_config = {
        "control": {
            "max_torque": 80.0,
        }
    }
    
    # 覆盖配置
    override_config = {
        "control": {
            "max_torque": 90.0,  # 这会覆盖上面的值
        },
        "episode": {
            "max_episode_steps": 3500,
        }
    }
    
    # 合并配置
    merged = OmegaConf.merge(
        OmegaConf.structured(GymEnvConfig),
        base_config,
        override_config
    )
    
    env = GymEnv(config=merged)
    
    print(f"环境创建成功")
    print(f"最大扭矩（应该是 90.0）: {env.config.control.max_torque}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    env.close()
    print()


def example_7_run_simulation():
    """示例 7: 运行简单的仿真循环"""
    print("=" * 60)
    print("示例 7: 运行简单的仿真")
    print("=" * 60)
    
    # 创建配置并修改参数
    config = OmegaConf.structured(GymEnvConfig)
    config.episode.max_episode_steps = 100
    
    env = GymEnv(config=config)
    obs, info = env.reset()
    
    total_reward = 0.0
    for step in range(10):
        action = env.action_space.sample()  # 随机动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 5 == 0:
            print(f"步骤 {step}: 观测 = {obs[:2]}, 奖励 = {reward:.4f}")
        
        if terminated or truncated:
            break
    
    print(f"总奖励: {total_reward:.4f}")
    env.close()
    print()


def example_8_save_and_load_config():
    """示例 8: 保存和加载配置"""
    print("=" * 60)
    print("示例 8: 保存和加载配置")
    print("=" * 60)
    
    # 创建自定义配置
    config = GymEnvConfig()
    config.control.max_torque = 120.0
    config.episode.max_episode_steps = 6000
    
    # 转换为 OmegaConf 并保存
    config_omega = OmegaConf.structured(config)
    save_path = "tmp-workspace/my_custom_config.yaml"
    Path("tmp-workspace").mkdir(exist_ok=True)
    OmegaConf.save(config_omega, save_path)
    print(f"配置已保存到: {save_path}")
    
    # 从文件加载配置
    loaded_config = OmegaConf.load(save_path)
    # 与默认配置合并（确保所有字段都存在）
    base_config = OmegaConf.structured(GymEnvConfig)
    final_config = OmegaConf.merge(base_config, loaded_config)
    
    env = GymEnv(config=final_config)
    print(f"从 {save_path} 加载配置成功")
    print(f"最大扭矩: {env.config.control.max_torque}")
    print(f"最大步数: {env.config.episode.max_episode_steps}")
    env.close()
    print()


if __name__ == "__main__":
    example_1_default_config()
    example_2_dict_config()
    example_3_structured_config()
    example_4_yaml_config()
    example_5_omegaconf_api()
    example_6_mixed_config()
    example_7_run_simulation()
    example_8_save_and_load_config()
    
    print("=" * 60)
    print("所有示例运行完成！")
    print("=" * 60)
