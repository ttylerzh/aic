from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle as pkl

import numpy as np


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = resolve_run_dir(args.run)
    print(f"wandb_run={run_dir}")
    print_summary(run_dir)
    print_history(run_dir)
    if args.checkpoint_path is not None:
        summarize_transitions(args.checkpoint_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize AIC HIL-SERL local wandb and replay diagnostics."
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="Local wandb run directory. Defaults to the newest wandb/run-*.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("data/checkpoints/task1_rlpd_xyz3"),
        help="Checkpoint directory containing buffer/demo_buffer transition pickles.",
    )
    return parser.parse_args(argv)


def resolve_run_dir(path: Path | None) -> Path:
    if path is not None:
        return path
    runs = sorted(Path("wandb").glob("run-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError("No local wandb/run-* directory found.")
    return runs[-1]


def print_summary(run_dir: Path) -> None:
    summary_path = run_dir / "files" / "wandb-summary.json"
    if not summary_path.exists():
        print("wandb_summary=missing")
        return
    summary = json.loads(summary_path.read_text())
    keys = [
        "_step",
        "learner/replay_buffer_size",
        "learner/demo_buffer_size",
        "critic/critic_loss",
        "critic/predicted_qs",
        "critic/target_qs",
        "critic/rewards",
        "actor/actor_loss",
        "actor/entropy",
        "actor/temperature",
        "environment/episode/success",
        "environment/episode/success_with_intervention",
        "environment/episode/success_without_intervention",
        "environment/episode/success_after_intervention",
        "environment/episode/intervention_fraction",
        "environment/episode/full_takeover_probability",
        "environment/episode/full_takeover_warmup_active",
        "environment/episode/takeover_mode_full_count",
        "environment/episode/takeover_mode_recover_count",
        "environment/episode/phase_insert_steps",
        "environment/episode/phase_escape_steps",
        "environment/episode/phase_align_steps",
    ]
    print("[wandb_summary]")
    for key in keys:
        if key in summary:
            print(f"  {key}: {summary[key]}")


def print_history(run_dir: Path) -> None:
    records = read_wandb_history(run_dir)
    if not records:
        print("[wandb_history]\n  records=0")
        return

    print("[wandb_history]")
    print(f"  records={len(records)}")
    for key in (
        "critic/critic_loss",
        "critic/predicted_qs",
        "critic/target_qs",
        "critic/rewards",
        "actor/actor_loss",
        "actor/entropy",
        "actor/temperature",
        "learner/replay_buffer_size",
        "learner/demo_buffer_size",
    ):
        values = numeric_history(records, key)
        if values:
            first_step, first_value = values[0]
            last_step, last_value = values[-1]
            print(
                f"  {key}: first=({first_step}, {first_value:.6g}) "
                f"last=({last_step}, {last_value:.6g}) "
                f"min={min(v for _, v in values):.6g} "
                f"max={max(v for _, v in values):.6g}"
            )

    episodes = [record for record in records if "environment/episode/success" in record]
    if episodes:
        success = sum(float(record.get("environment/episode/success", 0.0)) for record in episodes)
        success_without_values = [
            float(record["environment/episode/success_without_intervention"])
            for record in episodes
            if "environment/episode/success_without_intervention" in record
        ]
        success_with_values = [
            float(record["environment/episode/success_with_intervention"])
            for record in episodes
            if "environment/episode/success_with_intervention" in record
        ]
        intervention_fraction = [
            float(record["environment/episode/intervention_fraction"])
            for record in episodes
            if "environment/episode/intervention_fraction" in record
        ]
        print(f"  episode_records={len(episodes)}")
        print(f"  episode_success_sum={success:.0f}")
        if success_without_values:
            print(
                "  success_without_intervention_sum="
                f"{sum(success_without_values):.0f}"
            )
        else:
            print("  success_without_intervention_sum=missing")
        if success_with_values:
            print(
                "  success_with_intervention_sum="
                f"{sum(success_with_values):.0f}"
            )
        else:
            print("  success_with_intervention_sum=missing")
        if intervention_fraction:
            print(
                "  intervention_fraction_mean="
                f"{float(np.mean(intervention_fraction)):.4f}"
            )


def read_wandb_history(run_dir: Path) -> list[dict[str, object]]:
    files = sorted(run_dir.glob("run-*.wandb"))
    if not files:
        return []

    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal.datastore import DataStore

    records = []
    for path in files:
        data_store = DataStore()
        data_store.open_for_scan(str(path))
        try:
            while True:
                data = data_store.scan_data()
                if data is None:
                    break
                record = wandb_internal_pb2.Record()
                record.ParseFromString(data)
                if record.WhichOneof("record_type") != "history":
                    continue
                row = {}
                for item in record.history.item:
                    row[history_item_key(item)] = json.loads(item.value_json)
                records.append(row)
        finally:
            data_store.close()
    return records


def history_item_key(item) -> str:
    nested_key = list(item.nested_key)
    if nested_key:
        return "/".join(str(part) for part in nested_key)
    return str(item.key)


def numeric_history(records: list[dict[str, object]], key: str) -> list[tuple[int, float]]:
    values = []
    for index, record in enumerate(records):
        if key not in record:
            continue
        value = record[key]
        if not isinstance(value, (int, float)):
            continue
        step = record.get("_step", index)
        if not isinstance(step, (int, float)):
            step = index
        values.append((int(step), float(value)))
    return values


def summarize_transitions(checkpoint_path: Path) -> None:
    print("[transition_buffers]")
    for folder in ("buffer", "demo_buffer"):
        folder_path = checkpoint_path / folder
        paths = sorted(
            folder_path.glob("transitions_*.pkl"),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        transitions = []
        for path in paths:
            with path.open("rb") as f:
                transitions.extend(pkl.load(f))
        summary = summarize_transition_list(transitions)
        print(f"  {folder}: files={len(paths)} transitions={len(transitions)}")
        for key, value in summary.items():
            print(f"    {key}: {value}")


def summarize_transition_list(transitions: list[dict]) -> dict[str, object]:
    positive_rewards = 0
    positive_intervention_rewards = 0
    positive_policy_rewards = 0
    intervention_steps = 0
    policy_steps = 0
    phase_counts: dict[str, int] = {}
    takeover_step_counts: dict[str, int] = {}
    takeover_segment_counts: dict[str, int] = {}
    policy_actions = []
    intervention_actions = []

    episodes = split_episodes(transitions)
    successful_episodes = 0
    successful_with_intervention = 0
    successful_without_intervention = 0
    successful_after_intervention = 0

    for episode in episodes:
        episode_success = False
        episode_intervention = False
        episode_last_reward_intervened = False
        in_intervention_segment = False
        for transition in episode:
            info = transition.get("infos") or transition.get("info") or {}
            action = _action(transition)
            intervened = bool(info.get("auto_intervention", False))
            if intervened:
                intervention_steps += 1
                episode_intervention = True
                phase = str(info.get("auto_intervention_phase", "unknown"))
                mode = str(info.get("auto_intervention_takeover_mode", "unknown"))
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
                takeover_step_counts[mode] = takeover_step_counts.get(mode, 0) + 1
                if not in_intervention_segment:
                    takeover_segment_counts[mode] = (
                        takeover_segment_counts.get(mode, 0) + 1
                    )
                    in_intervention_segment = True
                if action is not None:
                    intervention_actions.append(action)
            else:
                policy_steps += 1
                in_intervention_segment = False
                if action is not None:
                    policy_actions.append(action)

            reward = _reward(transition)
            if reward > 0.0:
                positive_rewards += 1
                episode_success = True
                episode_last_reward_intervened = intervened
                if intervened:
                    positive_intervention_rewards += 1
                else:
                    positive_policy_rewards += 1
            if bool(info.get("success", False)):
                episode_success = True

        if episode_success:
            successful_episodes += 1
            if episode_intervention:
                successful_with_intervention += 1
            else:
                successful_without_intervention += 1
            if episode_intervention and not episode_last_reward_intervened:
                successful_after_intervention += 1

    return {
        "episodes": len(episodes),
        "successful_episodes": successful_episodes,
        "successful_with_intervention": successful_with_intervention,
        "successful_without_intervention": successful_without_intervention,
        "successful_after_intervention": successful_after_intervention,
        "positive_rewards": positive_rewards,
        "positive_intervention_rewards": positive_intervention_rewards,
        "positive_policy_rewards": positive_policy_rewards,
        "intervention_steps": intervention_steps,
        "policy_steps": policy_steps,
        "phase_counts": phase_counts,
        "takeover_step_counts": takeover_step_counts,
        "takeover_segment_counts": takeover_segment_counts,
        "policy_action_stats": action_stats(policy_actions),
        "intervention_action_stats": action_stats(intervention_actions),
    }


def split_episodes(transitions: list[dict]) -> list[list[dict]]:
    episodes = []
    current = []
    for transition in transitions:
        current.append(transition)
        info = transition.get("infos") or transition.get("info") or {}
        if _done(transition) or isinstance(info.get("episode"), dict):
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    return episodes


def action_stats(actions: list[np.ndarray]) -> dict[str, object]:
    if not actions:
        return {"n": 0}
    values = np.asarray(actions, dtype=np.float32)
    return {
        "n": int(values.shape[0]),
        "mean": np.round(values.mean(axis=0), 4).tolist(),
        "abs_mean": np.round(np.abs(values).mean(axis=0), 4).tolist(),
        "std": np.round(values.std(axis=0), 4).tolist(),
        "z_negative_fraction": float((values[:, 2] < 0.0).mean())
        if values.shape[1] >= 3
        else None,
    }


def _reward(transition: dict) -> float:
    return float(
        np.asarray(transition.get("rewards", transition.get("reward", 0.0)))
        .reshape(-1)[0]
    )


def _done(transition: dict) -> bool:
    if "dones" not in transition and "done" not in transition:
        return False
    return bool(
        np.asarray(transition.get("dones", transition.get("done", False)))
        .reshape(-1)[0]
    )


def _action(transition: dict) -> np.ndarray | None:
    if "actions" in transition:
        value = transition["actions"]
    elif "action" in transition:
        value = transition["action"]
    else:
        return None
    action = np.asarray(value, dtype=np.float32).reshape(-1)
    if action.size == 0:
        return None
    return action[:3]


if __name__ == "__main__":
    main()
