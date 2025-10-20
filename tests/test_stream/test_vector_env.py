"""
向量化环境 (VectorGymEnv) 演示脚本

演示如何使用向量化环境进行并行环境步进。
"""

from parnassus.envs.arm_vector import VectorGymEnv


def main():
    # 创建包含2个并行环境的向量化环境
    num_envs = 2
    env = VectorGymEnv(num_envs=num_envs)

    try:
        # 重置环境
        print("重置环境...")
        obs, info = env.reset(seed=[123] * num_envs)
        print(f"观测形状: {obs.shape}")
        print(f"观测: {obs}")
        print(f"信息: {info}\n")

        # 执行几步
        print("执行环境步进...")
        for step in range(3):
            print(f"--- 步 {step + 1} ---")
            action = env.action_space.sample()
            print(f"动作: {action}")

            step_obs, reward, terminated, truncated, info = env.step(action)

            print(f"观测形状: {step_obs.shape}")
            print(f"奖励: {reward}")
            print(f"终止: {terminated}")
            print(f"截断: {truncated}\n")

    finally:
        env.close()
        print("环境已关闭")


if __name__ == "__main__":
    main()
