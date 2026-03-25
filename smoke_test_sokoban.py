#!/usr/bin/env python3
import thinker
import numpy as np


def main():
    env_n = 16  # batch size
    env = thinker.make("Sokoban-v0", env_n=env_n, gpu=False)
    state, info = env.reset()

    for _ in range(20):
        primary_action = np.random.randint(5, size=env_n)
        reset_action = np.random.randint(2, size=env_n)
        step_out = env.step(primary_action, reset_action)
        if len(step_out) == 5:
            state, reward, done, truncated_done, info = step_out
        else:
            state, reward, done, info = step_out

    print(state["tree_reps"].shape, state["real_states"].shape)
    env.close()


if __name__ == "__main__":
    main()
