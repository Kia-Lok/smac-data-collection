import time #Used to measure REAL TIME speed

import gymnasium as gym
import numpy as np

import smaclite  # noqa

RENDER = False #Pri sch drawing of battle layout
USE_CPP_RVO2 = False #CMake is cooked in DSO env


def main():
    env = "10m_vs_11m" #One of the battle scenarios
    """Possible battle scenarios: 
    10m_vs_11m
    27m_vs_30m
    2c_vs_64zg
    2s3z
    2s_vs_1sc
    3s5z
    3s5z_vs_3s6z
    3s_vs_5z
    bane_vs_bane
    corridor
    10m_vs_11m
    MMM
    MM2
    """
    env = gym.make(f"smaclite/{env}-v0", use_cpp_rvo2=USE_CPP_RVO2)
    
    episode_num = 20 #Number of battles
    total_time = 0
    total_timesteps = 0
    
    for i in range(episode_num):
        obs, _ = env.reset() #reset env for a fresh battle. Obs is the observation returned by Env (Need it)

        if RENDER:
            env.render()

        #Initialisation of Variables
        done = False
        episode_reward = 0
        timer = time.time()
        episode_time = 0
        timestep_no = 0

        #Example.py runs an algorithm that takes random action
        while not done and timestep_no < 200:
            actions = []
            avail_actions = env.unwrapped.get_avail_actions()
            for i in range(env.unwrapped.n_agents):
                avail_indices = [a for a, valid in enumerate(avail_actions[i]) if valid]
                actions.append(int(np.random.choice(avail_indices)))
                # time.sleep(1/2)
            timer = time.time()
            obs, reward, done, truncated, info = env.step(actions)
            episode_time += time.time() - timer
            episode_reward += reward
            timestep_no += 1
        print(f"Total reward in episode {episode_reward}")
        print(
            f"Episode {i} took {episode_time} seconds " f"and {timestep_no} timesteps."
        )
        print(f"Average per timestep: {episode_time/timestep_no}")
        total_time += episode_time
        total_timesteps += timestep_no
    print(f"Average time per timestep: {total_time/total_timesteps}")
    env.close()


if __name__ == "__main__":
    main()
