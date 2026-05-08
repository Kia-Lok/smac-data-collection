import argparse
import csv
import json
from pathlib import Path
from typing import List, Optional, Tuple

import gymnasium as gym
import numpy as np
import smaclite  # noqa: F401
import h5py


# ============================================================
# POLICY / AGENT ALGORITHM CHUNK
# Replace this later with heuristic agents, trained MARL agents,
# scripted policies, replay policies, etc.
# ============================================================

def random_valid_policy(avail_actions: np.ndarray, rng: np.random.Generator) -> List[int]:
    """
    Pick one random valid action per agent.
    """
    actions = []

    for agent_id in range(avail_actions.shape[0]):
        valid_action_ids = np.flatnonzero(avail_actions[agent_id])

        if len(valid_action_ids) == 0:
            raise RuntimeError(f"Agent {agent_id} has no valid actions.")

        actions.append(int(rng.choice(valid_action_ids)))

    return actions


# ============================================================
# HELPERS
# ============================================================

def safe_get_state(env) -> Optional[np.ndarray]:
    if hasattr(env.unwrapped, "get_state"):
        return np.asarray(env.unwrapped.get_state(), dtype=np.float32)
    return None


def write_manifest(manifest_path: Path, row: dict):
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

def encode_joint_action_onehot(
    actions: List[int],
    n_agents: int,
    n_actions: int,
) -> np.ndarray:
    """
    Convert joint discrete actions into flat one-hot vector.

    Example:
        n_agents = 3
        n_actions = 12
        output shape = 36
    """
    out = np.zeros((n_agents, n_actions), dtype=np.float32)

    for agent_id, action_id in enumerate(actions):
        out[agent_id, int(action_id)] = 1.0

    return out.reshape(-1)

def encode_smaclite_state_as_entities(
    state_t: np.ndarray,
    max_entities: int,
    entity_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert SMAClite global state into padded entity tokens.

    TODO:
    Replace the simple fallback below with real parsing:
        ally tokens
        enemy tokens
        previous-action info attached to ally tokens

    Output:
        entities:    (max_entities, entity_dim)
        entity_mask: (max_entities,)
    """
    entities = np.zeros((max_entities, entity_dim), dtype=np.float32)
    entity_mask = np.zeros((max_entities,), dtype=np.float32)

    if state_t is None:
        return entities, entity_mask

    # Temporary fallback: store the whole global state as one token.
    # This lets you test the LeWM pipeline first.
    flat = np.asarray(state_t, dtype=np.float32).reshape(-1)
    length = min(len(flat), entity_dim)

    entities[0, :length] = flat[:length]
    entity_mask[0] = 1.0

    return entities, entity_mask

def pad_episode_array(
    episodes: List[np.ndarray],
    target_shape_tail: Tuple[int, ...],
    dtype,
) -> np.ndarray:
    """
    Pad variable-length episode arrays into one dense array.

    Input:
        episodes:
            List of arrays shaped:
                (episode_len_i, *target_shape_tail)

    Output:
        Padded array shaped:
            (num_episodes, max_episode_len, *target_shape_tail)
    """
    if len(episodes) == 0:
        raise ValueError("Cannot pad empty episode list.")

    max_len = max(ep.shape[0] for ep in episodes)

    out = np.zeros(
        (len(episodes), max_len, *target_shape_tail),
        dtype=dtype,
    )

    for i, ep in enumerate(episodes):
        if ep.shape[1:] != target_shape_tail:
            raise ValueError(
                f"Episode {i} has tail shape {ep.shape[1:]}, "
                f"expected {target_shape_tail}"
            )
        out[i, : ep.shape[0]] = ep

    return out


def pad_valid_array(episodes: List[np.ndarray]) -> np.ndarray:
    """
    Pad per-episode valid masks.

    Input:
        List of arrays shaped:
            (episode_len_i,)

    Output:
        Shape:
            (num_episodes, max_episode_len)

    True means real timestep/state.
    False means padding.
    """
    if len(episodes) == 0:
        raise ValueError("Cannot pad empty valid-mask list.")

    max_len = max(ep.shape[0] for ep in episodes)
    out = np.zeros((len(episodes), max_len), dtype=np.bool_)

    for i, ep in enumerate(episodes):
        out[i, : ep.shape[0]] = ep

    return out

def write_hdf5_dataset(
    h5_path: Path,
    *,
    entities: np.ndarray,
    entity_mask: np.ndarray,
    action: np.ndarray,
    valid: np.ndarray,
    rewards: Optional[np.ndarray],
    dones: Optional[np.ndarray],
    episode_lengths: np.ndarray,
    metadata: dict,
):
    """
    Write SMAClite data in a LeWM-compatible HDF5 format.

    Main training keys:
        entities:     (E, L, max_entities, entity_dim)
        entity_mask:  (E, L, max_entities)
        action:       (E, L, joint_action_dim)
        valid:        (E, L)

    E = number of episodes
    L = padded max episode sequence length
    """

    with h5py.File(h5_path, "w") as f:
        # Main LeWM training datasets.
        f.create_dataset(
            "entities",
            data=entities,
            compression="gzip",
            compression_opts=4,
        )
        f.create_dataset(
            "entity_mask",
            data=entity_mask,
            compression="gzip",
            compression_opts=4,
        )
        f.create_dataset(
            "action",
            data=action,
            compression="gzip",
            compression_opts=4,
        )
        f.create_dataset(
            "valid",
            data=valid.astype(np.bool_),
            compression="gzip",
            compression_opts=4,
        )

        # Optional debugging / later evaluation datasets.
        if rewards is not None:
            f.create_dataset(
                "reward",
                data=rewards,
                compression="gzip",
                compression_opts=4,
            )

        if dones is not None:
            f.create_dataset(
                "done",
                data=dones.astype(np.bool_),
                compression="gzip",
                compression_opts=4,
            )

        f.create_dataset(
            "episode_length",
            data=episode_lengths.astype(np.int64),
        )

        # Metadata.
        for k, v in metadata.items():
            f.attrs[k] = v
def pad_scalar_episode_array(
        episodes: List[np.ndarray],
        dtype,
    ) -> np.ndarray:
        """
        Pad variable-length scalar episode arrays.

        Input:
            List of arrays shaped:
                (episode_len_i,)

        Output:
            (num_episodes, max_episode_len)
        """
        if len(episodes) == 0:
            raise ValueError("Cannot pad empty episode list.")

        max_len = max(ep.shape[0] for ep in episodes)

        out = np.zeros((len(episodes), max_len), dtype=dtype)

        for i, ep in enumerate(episodes):
            out[i, : ep.shape[0]] = ep

        return out

# ============================================================
# MAIN COLLECTION
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="MMM2")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-timesteps", type=int, default=200)
    parser.add_argument("--output-dir", type=str, default="dataset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-cpp-rvo2", action="store_true")

    # New LeWM-specific arguments.
    # max_entities is the padded number of entity tokens per state.
    # entity_dim is the feature size of each entity token.
    #
    # With the temporary fallback encoder, the whole flat global state is
    # stored as one token of size entity_dim.
    parser.add_argument("--max-entities", type=int, default=32)
    parser.add_argument("--entity-dim", type=int, default=128)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    env_id = f"smaclite/{args.scenario}-v0"
    env = gym.make(env_id, use_cpp_rvo2=args.use_cpp_rvo2)

    print(f"Environment: {env_id}")
    print(f"n_agents: {env.unwrapped.n_agents}")
    print(f"n_actions: {env.unwrapped.n_actions}")
    print(f"max_entities: {args.max_entities}")
    print(f"entity_dim: {args.entity_dim}")
    print(f"Saving to: {output_dir.resolve()}")

    n_agents = int(env.unwrapped.n_agents)
    n_actions = int(env.unwrapped.n_actions)
    joint_action_dim = n_agents * n_actions

    # ------------------------------------------------------------
    # New LeWM-ready per-episode sequence arrays.
    #
    # Each episode will become:
    #   lewm_entities:    (T + 1, max_entities, entity_dim)
    #   lewm_entity_mask: (T + 1, max_entities)
    #   lewm_actions:     (T + 1, joint_action_dim)
    #
    # The +1 is because LeWM needs next-state targets:
    #   entities[t], action[t] -> entities[t+1]
    #
    # The final action is a dummy zero vector so array lengths match.
    # ------------------------------------------------------------
    all_episode_entities = []
    all_episode_entity_masks = []
    all_episode_action_onehots = []
    all_episode_valid = []
    all_episode_rewards = []
    all_episode_dones = []
    all_episode_lengths = []

    episode_summaries = []

    try:
        for episode_idx in range(args.episodes):
            obs, info = env.reset()
            obs = np.asarray(obs, dtype=np.float32)

            done = False
            timestep = 0
            episode_return = 0.0

            # Per-episode LeWM buffers.
            episode_entities = []
            episode_entity_masks = []
            episode_action_onehots = []
            episode_valid = []
            episode_rewards = []
            episode_dones = []

            while not done and timestep < args.max_timesteps:
                # ------------------------------------------------------------
                # 1. Record current observation/state BEFORE action.
                # ------------------------------------------------------------
                obs_t = obs
                avail_actions_t = np.asarray(
                    env.unwrapped.get_avail_actions(),
                    dtype=np.int8,
                )
                state_t = safe_get_state(env)

                # Convert current global state into LeWM entity tokens.
                entities_t, entity_mask_t = encode_smaclite_state_as_entities(
                    state_t=state_t,
                    max_entities=args.max_entities,
                    entity_dim=args.entity_dim,
                )

                # ------------------------------------------------------------
                # 2. Pick legal joint action.
                # ------------------------------------------------------------
                actions_t = random_valid_policy(avail_actions_t, rng)

                # Convert joint discrete action IDs into flat one-hot vector.
                action_onehot_t = encode_joint_action_onehot(
                    actions=actions_t,
                    n_agents=n_agents,
                    n_actions=n_actions,
                )

                # ------------------------------------------------------------
                # 3. Step environment.
                # ------------------------------------------------------------
                next_obs, reward, terminated, truncated, step_info = env.step(actions_t)

                next_obs = np.asarray(next_obs, dtype=np.float32)
                reward = float(reward)
                done = bool(terminated or truncated)
                # ------------------------------------------------------------
                # 5. Store LeWM sequence data for current timestep.
                # ------------------------------------------------------------
                episode_entities.append(entities_t)
                episode_entity_masks.append(entity_mask_t)
                episode_action_onehots.append(action_onehot_t)
                episode_valid.append(True)
                episode_rewards.append(reward)
                episode_dones.append(done)

                episode_return += reward
                obs = next_obs
                timestep += 1

            # ------------------------------------------------------------
            # 7. Store FINAL next state for LeWM target.
            #
            # If the episode has T actions, we need T+1 states:
            #   state_0, state_1, ..., state_T
            #
            # This final state is the target for the last real action.
            # ------------------------------------------------------------
            final_state = safe_get_state(env)

            final_entities, final_entity_mask = encode_smaclite_state_as_entities(
                state_t=final_state,
                max_entities=args.max_entities,
                entity_dim=args.entity_dim,
            )

            episode_entities.append(final_entities)
            episode_entity_masks.append(final_entity_mask)

            # Dummy final action so actions also have length T+1.
            # It should not be used to predict beyond the final state.
            episode_action_onehots.append(
                np.zeros((joint_action_dim,), dtype=np.float32)
            )
            episode_valid.append(True)
            #T+1 step
            episode_rewards.append(0.0)
            episode_dones.append(True)

            # Store full episode sequence.
            all_episode_entities.append(np.asarray(episode_entities, dtype=np.float32))
            all_episode_entity_masks.append(np.asarray(episode_entity_masks, dtype=np.float32))
            all_episode_action_onehots.append(np.asarray(episode_action_onehots, dtype=np.float32))
            all_episode_valid.append(np.asarray(episode_valid, dtype=np.bool_))
            all_episode_rewards.append(np.asarray(episode_rewards, dtype=np.float32))
            all_episode_dones.append(np.asarray(episode_dones, dtype=np.bool_))
            all_episode_lengths.append(len(episode_entities))

            episode_summaries.append(
                {
                    "episode_idx": episode_idx,
                    "timesteps": timestep,
                    "total_reward": episode_return,
                    "ended_by_done": done,
                }
            )

            print(
                f"Episode {episode_idx:06d} | "
                f"timesteps={timestep} | "
                f"return={episode_return:.4f} | "
                f"lewm_seq_len={len(episode_entities)}"
            )

    finally:
        env.close()

    stem = f"smaclite_{args.scenario}_random_seed{args.seed}"

    h5_path = output_dir / f"{stem}.h5"
    parquet_path = output_dir / f"{stem}.parquet"
    manifest_path = output_dir / "manifest.csv"

    # ------------------------------------------------------------
    # Pad LeWM-ready episode arrays.
    # ------------------------------------------------------------
    lewm_entities = pad_episode_array(
        all_episode_entities,
        target_shape_tail=(args.max_entities, args.entity_dim),
        dtype=np.float32,
    )

    lewm_entity_mask = pad_episode_array(
        all_episode_entity_masks,
        target_shape_tail=(args.max_entities,),
        dtype=np.float32,
    )

    lewm_actions = pad_episode_array(
        all_episode_action_onehots,
        target_shape_tail=(joint_action_dim,),
        dtype=np.float32,
    )

    lewm_valid = pad_valid_array(all_episode_valid)

    lewm_rewards = pad_scalar_episode_array(
        all_episode_rewards,
        dtype=np.float32,
    )

    lewm_dones = pad_scalar_episode_array(
        all_episode_dones,
        dtype=np.bool_,
    )

    episode_lengths = np.asarray(all_episode_lengths, dtype=np.int64)

    write_hdf5_dataset(
        h5_path,
        entities=lewm_entities,
        entity_mask=lewm_entity_mask,
        action=lewm_actions,
        valid=lewm_valid,
        rewards=lewm_rewards,
        dones=lewm_dones,
        episode_lengths=episode_lengths,
        metadata={
            "scenario": args.scenario,
            "episodes": args.episodes,
            "max_timesteps": args.max_timesteps,
            "seed": args.seed,
            "n_agents": n_agents,
            "n_actions": n_actions,
            "joint_action_dim": joint_action_dim,
            "max_entities": args.max_entities,
            "entity_dim": args.entity_dim,
        },
    )

    total_timesteps = len(lewm_rewards)
    total_return = float(np.sum(lewm_rewards))

    write_manifest(
        manifest_path,
        {
            "scenario": args.scenario,
            "episodes": args.episodes,
            "max_timesteps": args.max_timesteps,
            "seed": args.seed,
            "n_agents": n_agents,
            "n_actions": n_actions,
            "joint_action_dim": joint_action_dim,
            "max_entities": args.max_entities,
            "entity_dim": args.entity_dim,
            "total_timesteps": total_timesteps,
            "total_return": total_return,
            "h5_path": str(h5_path.as_posix()),
        },
    )

    print("\nSaved combined dataset:")
    print(f"HDF5:     {h5_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Total timesteps: {total_timesteps}")
    print("\nLeWM array shapes:")
    print(f"lewm_entities:     {lewm_entities.shape}")
    print(f"lewm_entity_mask:  {lewm_entity_mask.shape}")
    print(f"lewm_actions:      {lewm_actions.shape}")
    print(f"lewm_valid:        {lewm_valid.shape}")


if __name__ == "__main__":
    main()