import thinker
import numpy as np
import torch

if __name__ == "__main__":
    env_n = 16
    env = thinker.make("Sokoban-v0", env_n=env_n, gpu=False)
    s, info = env.reset()
    for _ in range(20):
        a1 = np.random.randint(5, size=env_n)
        a2 = np.random.randint(2, size=env_n)
        s, r, d, td, info = env.step(a1, a2)
    print("Success! Shapes:", s["tree_reps"].shape, s["real_states"].shape)
    env.close()
