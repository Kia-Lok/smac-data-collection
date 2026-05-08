import gymnasium as gym
import numpy as np
from PIL import Image
import smaclite


def main():
    env = gym.make(
        "smaclite/MMM2-v0",
        use_cpp_rvo2=False,
        render_mode="rgb_array",
    )

    obs, info = env.reset()

    frame = env.render()

    print("Frame shape:", frame.shape)
    print("Frame dtype:", frame.dtype)

    image = Image.fromarray(frame)
    image.save("test_frame.png")

    print("Saved test_frame.png")

    env.close()


if __name__ == "__main__":
    main()