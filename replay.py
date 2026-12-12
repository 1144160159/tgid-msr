"""Run BoT five-shot checkpoint inference on the evaluation episodes."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE
UID = "BoT-seed42-k5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="External asset directory containing data/")
    parser.add_argument("--output", type=Path, required=True, help="A new isolated evaluation directory")
    parser.add_argument("--episodes", type=Path, required=True, help="External BoT episode manifest (.npz)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--draws", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    assets = args.assets.resolve()
    episodes_path = args.episodes.resolve()

    if not args.worker:
        entry = json.loads((HERE / "configs/release.json").read_text())["scenes"][UID]
        reference = json.loads((HERE / "configs/statistical_reference.json").read_text())
        ckpt_root = ROOT if (ROOT / entry["checkpoint"]).is_file() else assets
        required = [ckpt_root / entry["checkpoint"], assets / reference["file"], episodes_path]
        required.extend(
            assets / "data" / name
            for name in ["datasets.json", "input_fields.json", "BoT/flows.pt", "BoT/inputs.npz"]
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            parser.error("Missing assets:\n" + "\n".join(missing))
        if args.check_only:
            print("BoT checkpoint, episode manifest, and required external asset files found.")
            return
        work = args.output.resolve()
        work.mkdir(parents=True, exist_ok=False)
        for name in ["tgid", "configs"]:
            shutil.copytree(HERE / name, work / name)
        (work / "data").symlink_to(assets / "data", target_is_directory=True)
        (work / "checkpoints").symlink_to(ckpt_root / "checkpoints", target_is_directory=True)
        (work / "reports").mkdir()
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--assets",
                str(assets),
                "--episodes",
                str(episodes_path),
                "--output",
                str(work),
                "--device",
                args.device,
                "--draws",
                str(args.draws),
            ],
            check=True,
        )
        return

    import numpy as np

    sys.path.insert(0, str(args.output.resolve()))
    from tgid import runtime
    from tgid.detector import TGIDMSR
    from tgid.flows import episode_inputs

    runtime.set_evaluation_seed(42)
    model = TGIDMSR(UID, device=args.device)
    with np.load(episodes_path) as manifest:
        bindings = [
            {key: manifest[f"{key}_{i}"] for key in ["support_ids", "support_labels", "query_ids"]}
            for i in range(1, args.draws + 1)
        ]
    tasks = episode_inputs(model.state.base.contract, bindings)
    outputs = []
    for i, task in enumerate(tasks, 1):
        outputs.append(model.predict(task))
        print(f"BoT inference: episode {i}/{len(tasks)} complete", flush=True)
    probabilities = np.stack(outputs)
    rows = np.stack([task.query_row_ids for task in tasks])
    prediction = probabilities.argmax(2)
    np.savez_compressed(
        args.output / "BoT-predictions.npz",
        row_ids=rows,
        probabilities=probabilities,
        pred=prediction,
    )
    print(f"Saved {args.draws} episode predictions to {args.output / 'BoT-predictions.npz'}")


if __name__ == "__main__":
    main()
