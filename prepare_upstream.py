"""Apply experiment-specific edits to a separate, pinned VITA checkout."""

import argparse
from pathlib import Path
import subprocess


UPSTREAM_COMMIT = "f9ce88edaafe33aa673ad8ad0e6431ea26dd3b81"

EDITS = {
    "flare/configs/policy/vita.yaml": [(27, 1, "    name: simple_flow_net\n")],
    "flare/eval.py": [(0, 0, "import os\n"), (26, 0,
        '    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:\n'
        '        torch.backends.cudnn.enabled = False\n')],
    "flare/train.py": [(26, 0,
        '    if os.environ.get("VITA_DISABLE_CUDNN", "").lower() in {"1", "true", "yes"}:\n'
        '        torch.backends.cudnn.enabled = False\n')],
    "flare/utils/dataset_utils.py": [(119, 0, "            episode_indices_to_use=dataset.episodes,\n")],
    "gym-robomimic/pyproject.toml": [
        (13, 2,
         '    "robomimic@git+https://github.com/ian-chuang/robomimic.git@1203cd2192d409070239a9ce06b33e2a64298157",\n'
         '    "robosuite@git+https://github.com/ian-chuang/robosuite.git@4c8f2882f6ee7e1e132c20a859737f2535d65791"\n'),
    ],
    "gym-av-aloha/gym_av_aloha/datasets/av_aloha_dataset.py": [
        (25, 1, 'ROOT = Path(os.environ["FLARE_DATASETS_DIR"]) if "FLARE_DATASETS_DIR" in os.environ else Path(gym_av_aloha.__file__).resolve().parents[1] / "outputs"\n'),
        (267, 2, "        episode_dicts = {\n"),
        (271, 1, "        }\n"
            "        self.episode_data_index = get_episode_data_index(episode_dicts)\n"
            "        selected_episode_data_index = get_episode_data_index(episode_dicts, self.episodes)\n"),
        (281, 1, "        ep_data_index_np = {k: t.numpy() for k, t in selected_episode_data_index.items()}\n"),
        (323, 1, "        return self.length\n"),
        (327, 1, "        return len(self.episodes)\n"),
        (346, 1, "        return self.length\n"),
    ],
}

DTYPE_EDITS = {
    "flare/flow/flow_matchers.py": (68, "device=x.device"),
    "flare/models/pos_embed.py": (14, "device=device"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True)

    if Path(git("rev-parse", "--show-toplevel").strip()) != checkout:
        parser.error("Pass the root of the upstream checkout.")
    if git("rev-parse", "HEAD").strip() != UPSTREAM_COMMIT:
        parser.error(f"Run git checkout --detach {UPSTREAM_COMMIT} in the upstream checkout.")

    updates = {}
    for name in (*EDITS, *DTYPE_EDITS):
        original = git("show", f"HEAD:{name}")
        lines = original.splitlines(keepends=True)
        if name in DTYPE_EDITS:
            offset, token = DTYPE_EDITS[name]
            lines[offset] = lines[offset].replace(token, f"{token}, dtype=x.dtype", 1)
        for offset, count, replacement in reversed(EDITS.get(name, [])):
            lines[offset:offset + count] = replacement.splitlines(keepends=True)
        updated = "".join(lines)
        path = checkout / name
        if path.read_text() not in {original, updated}:
            parser.error(f"Refusing to overwrite local changes in {name}. Use a clean checkout.")
        updates[path] = updated

    for path, updated in updates.items():
        path.write_text(updated)
    print(f"Prepared upstream VITA at {checkout}")


if __name__ == "__main__":
    main()
