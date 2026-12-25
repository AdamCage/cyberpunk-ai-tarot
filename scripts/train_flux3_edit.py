"""Run a FLUX 3 edit phase from config/train_flux3_stops.yaml, or seal one resume point.

The experiment file holds rank, data, and the base model. The stop plan holds the
step count. Resume opens one sealed step and refuses a mismatched optimizer.
seal copies that step aside and does not train.
"""

import argparse
import copy
from filecmp import cmp
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

from safetensors import safe_open
import yaml

from build_train_edit_v3 import CONTROL, TARGET, check, prepare
from flux3_gpu_session import flux3_gpu_session
from verify_flux3_weights import default_models_root, verify_weights


ROOT = Path(__file__).resolve().parents[1]
TOOLKIT = ROOT / "vendor" / "ai-toolkit"
CONFIG = ROOT / "config" / "train_flux3_edit_v3.yaml"
STOPS = ROOT / "config" / "train_flux3_stops.yaml"
RESUME_ROOT = ROOT / "output" / "flux3_edit_v3" / "resume_points"
REVIEW_STEPS = 100
TOTAL_STEPS = 600
LATEST_SAVED_STEP = 1400
EXTEND_STEPS = 4000
EXTEND_SAVE_EVERY = 200
EXTEND_SAMPLE_EVERY = 200
# The step-600 config and the 4000-step request differ only in these fields.
EXTEND_DIFFERENCES = (
    ("train", "steps"),
    ("save", "save_every"),
    ("save", "max_step_saves_to_keep"),
    ("sample", "sample_every"),
)
# Step 4000 to 10000 also replaces the sample list. Job, dataset, rank, learning rate,
# and the base model still have to match the interrupted run.
CONTINUE_10000_DIFFERENCES = EXTEND_DIFFERENCES + (
    ("sample", "samples"),
)
CONTINUE_10000_RESUME_STEP = 4000
CONTINUE_10000_STEPS = 10000
CONTINUE_10000_SAVE_EVERY = 500
CONTINUE_10000_SAMPLE_EVERY = 500


def verify_checkpoint(run_dir, config, step):
    name = config["config"]["name"]
    expected = run_dir / f"{name}.safetensors"
    optimizer = run_dir / "optimizer.pt"
    saved_config = run_dir / "config.yaml"
    # ai-toolkit selects a checkpoint by creation time and loads optimizer.pt separately.
    # Require a single matching artifact so its selection cannot drift.
    if step == REVIEW_STEPS and list(run_dir.glob(f"{name}*")) != [expected]:
        raise ValueError(f"Expected the sole step-100 checkpoint in {run_dir}")
    if not expected.is_file() or not is_zipfile(optimizer):
        raise ValueError(f"Expected a checkpoint and a readable optimizer.pt in {run_dir}")
    if optimizer.stat().st_mtime_ns < expected.stat().st_mtime_ns:
        raise ValueError(f"optimizer.pt predates {expected}")
    if yaml.safe_load(saved_config.read_text(encoding="utf-8")) != config:
        raise ValueError(f"The saved step-{step} configuration differs from the requested configuration")
    with safe_open(expected, framework="numpy") as checkpoint:
        metadata = checkpoint.metadata() or {}
    if json.loads(metadata.get("training_info", "{}")).get("step") != step:
        raise ValueError(f"The checkpoint does not contain step {step}: {expected}")
    sample_count = len(config["config"]["process"][0]["sample"]["samples"])
    samples = list((run_dir / "samples").glob(f"*__{step:09d}_*.png"))
    if len(samples) != sample_count:
        raise ValueError(f"The step-{step} samples did not finish in {run_dir}")


def canonical_process(process, differences=EXTEND_DIFFERENCES):
    copied = copy.deepcopy(process)
    for section, key in differences:
        copied[section].pop(key, None)
    copied["training_folder"] = str(Path(copied["training_folder"]).resolve())
    for dataset in copied["datasets"]:
        dataset["folder_path"] = str(Path(dataset["folder_path"]).resolve())
        dataset["control_path"] = str(Path(dataset["control_path"]).resolve())
    return copied


def identity_differences(left, right, prefix=""):
    if left == right:
        return []
    if type(left) is not type(right):
        return [prefix or "process"]
    if isinstance(left, dict):
        found = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                found.append(path)
            else:
                found.extend(identity_differences(left[key], right[key], path))
        return found
    if isinstance(left, list):
        if len(left) != len(right):
            return [prefix or "process"]
        found = []
        for index, (item, other) in enumerate(zip(left, right)):
            found.extend(identity_differences(item, other, f"{prefix}[{index}]"))
        return found
    return [prefix or "process"]


def assert_same_completed_run(current, saved, differences=EXTEND_DIFFERENCES):
    if current.get("job") != saved.get("job") or current["config"]["name"] != saved["config"]["name"]:
        raise ValueError("job name differs from the interrupted run")
    found = identity_differences(
        canonical_process(current["config"]["process"][0], differences),
        canonical_process(saved["config"]["process"][0], differences),
    )
    if found:
        raise ValueError(
            "The interrupted run differs in job, dataset, rank, learning rate, or base model: "
            + ", ".join(found[:8])
        )


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint_step(path):
    with safe_open(path, framework="numpy") as checkpoint:
        info = json.loads((checkpoint.metadata() or {}).get("training_info", "{}"))
    step = info.get("step")
    if type(step) is not int:
        raise ValueError(f"The checkpoint has no training step: {path}")
    return step


def named_checkpoint(run_dir, name, step):
    """Open the file named for this step. A newer file in the same directory is not a candidate."""
    path = run_dir / f"{name}_{step:09d}.safetensors"
    if not path.is_file():
        raise ValueError(
            f"No checkpoint named for step {step}. Refusing to use the newest file in {run_dir}."
        )
    found = read_checkpoint_step(path)
    if found != step:
        raise ValueError(f"{path.name} contains step {found}, not {step}")
    return path


def tree_sha256(root):
    rows = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in resume snapshot: {path}")
        if path.is_file():
            rows.append(f"{path.relative_to(root).as_posix()}\t{file_sha256(path)}")
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def place_file(src, dst, *, copy):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or not dst.is_file() or file_sha256(dst) != file_sha256(src):
            raise ValueError(f"refusing to replace resume file {dst}")
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def copy_tree(src, dst):
    if not src.is_dir():
        raise ValueError(f"missing resume data snapshot: {src}")
    for path in sorted(src.rglob("*"), key=lambda item: item.relative_to(src).as_posix()):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in resume snapshot: {path}")
        target = dst / path.relative_to(src)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            place_file(path, target, copy=True)


def resume_point_dir(step, experiment_name):
    return RESUME_ROOT / experiment_name / f"step_{step}"


def verify_resume_point(point_dir, expected_step):
    record_path = Path(point_dir) / "point.json"
    if not record_path.is_file():
        raise ValueError(
            f"No sealed resume point for step {expected_step} at {point_dir}. "
            "Refusing to pick a checkpoint by creation time. "
            "An optimizer from a later save is not a substitute."
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("step") != expected_step:
        raise ValueError(
            f"incompatible optimizer: resume point step is {record.get('step')}, not {expected_step}"
        )
    weights = Path(point_dir) / record["weights"]
    optimizer = Path(point_dir) / record["optimizer"]
    config_path = Path(point_dir) / record["config"]
    data_dir = Path(point_dir) / record["data"]
    if file_sha256(weights) != record["weights_sha256"] or read_checkpoint_step(weights) != expected_step:
        raise ValueError(f"resume weights were substituted for step {expected_step}")
    if not is_zipfile(optimizer) or file_sha256(optimizer) != record["optimizer_sha256"]:
        raise ValueError(f"incompatible optimizer for step {expected_step}")
    if file_sha256(config_path) != record["config_sha256"]:
        raise ValueError(f"resume config checksum does not match step {expected_step}")
    if tree_sha256(data_dir) != record["data_sha256"]:
        raise ValueError(f"resume data snapshot checksum does not match step {expected_step}")
    return record


def seal_resume_point(destination, *, step, weights, optimizer, config, data_dir, source_weights):
    destination = Path(destination)
    if (destination / "point.json").is_file():
        verify_resume_point(destination, step)
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    place_file(weights, destination / "weights.safetensors", copy=True)
    place_file(optimizer, destination / "optimizer.pt", copy=True)
    place_file(config, destination / "config.yaml", copy=True)
    copy_tree(data_dir, destination / "data")
    record = {
        "step": step,
        "weights": "weights.safetensors",
        "weights_sha256": file_sha256(destination / "weights.safetensors"),
        "optimizer": "optimizer.pt",
        "optimizer_sha256": file_sha256(destination / "optimizer.pt"),
        "config": "config.yaml",
        "config_sha256": file_sha256(destination / "config.yaml"),
        "data": "data",
        "data_sha256": tree_sha256(destination / "data"),
        "source_weights": source_weights,
    }
    temporary = destination / "point.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination / "point.json")
    verify_resume_point(destination, step)
    return destination


def seal_numbered_step(step):
    """Copy one numbered checkpoint, its optimizer, the data snapshot, and the config.

    Refuses when a later checkpoint shows that optimizer.pt belongs to another step.
    Does not start training.
    """
    config = load_experiment()
    name = config["config"]["name"]
    run_dir = Path(config["config"]["process"][0]["training_folder"]) / name
    try:
        weights = named_checkpoint(run_dir, name, step)
    except ValueError as error:
        raise ValueError(
            f"incompatible optimizer for step {step}: {error}"
        ) from error
    optimizer = run_dir / "optimizer.pt"
    later = [
        path.name for path in run_dir.glob(f"{name}*.safetensors")
        if path.is_file() and path.resolve() != weights.resolve()
        and path.stat().st_mtime > weights.stat().st_mtime + 1
    ]
    if later or not optimizer.is_file() or not is_zipfile(optimizer):
        detail = ", ".join(later[:4]) or "optimizer.pt is missing or unreadable"
        raise ValueError(f"incompatible optimizer for step {step}: {detail}")
    if optimizer.stat().st_mtime + 1 < weights.stat().st_mtime:
        raise ValueError(f"incompatible optimizer for step {step}: optimizer.pt predates the checkpoint")
    saved_config = run_dir / "config.yaml"
    data_dir = run_dir / "input"
    relative = weights.relative_to(ROOT).as_posix()
    return seal_resume_point(
        resume_point_dir(step, name), step=step, weights=weights, optimizer=optimizer,
        config=saved_config, data_dir=data_dir, source_weights=relative,
    )


def load_experiment():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    # ai-toolkit runs with its own working directory. Resolve repo paths here.
    process = config["config"]["process"][0]
    process["training_folder"] = (ROOT / process["training_folder"]).as_posix()
    for dataset in process["datasets"]:
        for key in ("folder_path", "control_path"):
            dataset[key] = (ROOT / dataset[key]).as_posix()
    for sample in process["sample"]["samples"]:
        if sample.get("ctrl_img"):
            sample["ctrl_img"] = (ROOT / sample["ctrl_img"]).as_posix()
    return config


def load_stops():
    document = yaml.safe_load(STOPS.read_text(encoding="utf-8"))
    plans = document.get("plans") if isinstance(document, dict) else None
    if not isinstance(plans, dict):
        raise ValueError(f"{STOPS} has no plans")
    return plans


def apply_stop_plan(config, phase):
    plan = load_stops()[phase]
    process = config["config"]["process"][0]
    process["train"]["steps"] = plan["steps"]
    process["save"]["save_every"] = plan["save_every"]
    process["save"]["max_step_saves_to_keep"] = plan["max_step_saves_to_keep"]
    process["sample"]["sample_every"] = plan["sample_every"]
    if plan.get("isolated_run"):
        config["config"]["name"] = plan["isolated_run"]
    return plan


def load_config(phase):
    config = load_experiment()
    apply_stop_plan(config, phase)
    return config


def require_review_schedule(process):
    if process["train"]["steps"] != REVIEW_STEPS or process["train"].get("start_step") is not None:
        raise ValueError(f"{STOPS} review plan must stop at step 100 and use the checkpoint's own step")


def require_extend_schedule(process):
    train = process["train"]
    if train["steps"] != EXTEND_STEPS or train.get("start_step") is not None:
        raise ValueError(
            f"{STOPS} continue-4000 plan must request {EXTEND_STEPS} steps and leave the resume step in the checkpoint"
        )
    if process["save"]["save_every"] != EXTEND_SAVE_EVERY or process["sample"]["sample_every"] != EXTEND_SAMPLE_EVERY:
        raise ValueError(f"{STOPS} continue-4000 plan must save and sample every {EXTEND_SAVE_EVERY} steps")


def bind_run(config):
    process = config["config"]["process"][0]
    training_dir = ROOT / process["training_folder"]
    name = config["config"]["name"]
    run_dir = training_dir / name
    dataset = process["datasets"][0]
    source_dir = (ROOT / dataset["folder_path"]).parent
    if ROOT / dataset["control_path"] != source_dir / CONTROL.name:
        raise ValueError("The training targets and controls must use the same verified split")
    input_dir = run_dir / "input"
    targets = input_dir / TARGET.name
    controls = input_dir / CONTROL.name
    dataset["folder_path"] = targets.as_posix()
    dataset["control_path"] = controls.as_posix()
    env = os.environ.copy()
    models_root = default_models_root().resolve()
    env["MODELS_PATH"] = str(models_root)
    env["VIRTUAL_ENV"] = sys.prefix
    env["PYTHONUNBUFFERED"] = "1"
    return {
        "process": process,
        "training_dir": training_dir,
        "name": name,
        "run_dir": run_dir,
        "source_dir": source_dir,
        "input_dir": input_dir,
        "targets": targets,
        "controls": controls,
        "env": env,
        "models_root": models_root,
    }


def assert_resume_identity(process, saved_process):
    if (
        process["network"] != saved_process["network"]
        or process["train"]["lr"] != saved_process["train"]["lr"]
        or process["model"]["name_or_path"] != saved_process["model"]["name_or_path"]
        or process["model"].get("arch") != saved_process["model"].get("arch")
    ):
        raise ValueError("resume point does not match the experiment rank, learning rate, or base model")


def prepare_isolated_resume(phase, expected_step, schedule_check, verify_model_weights):
    """Open one sealed step in a new run directory. Does not select a file by creation time."""
    experiment_name = load_experiment()["config"]["name"]
    config = load_config(phase)
    process = config["config"]["process"][0]
    schedule_check(process)
    if config["config"]["name"] == experiment_name:
        raise ValueError(f"{phase} must launch in an isolated run directory")
    point_dir = resume_point_dir(expected_step, experiment_name)
    verify_resume_point(point_dir, expected_step)
    run = bind_run(config)
    saved = yaml.safe_load((point_dir / "config.yaml").read_text(encoding="utf-8"))
    saved_process = saved["config"]["process"][0]
    assert_resume_identity(process, saved_process)
    saved_samples = saved_process["sample"]["samples"]
    new_samples = process["sample"]["samples"]
    if new_samples[: len(saved_samples)] != saved_samples:
        raise ValueError("The sealed sample prompts must stay a prefix of the experiment samples")
    for sample in new_samples:
        ctrl = Path(sample["ctrl_img"])
        if not sample_control_allowed(ctrl):
            raise ValueError(f"Sample control must be a classic scan or training control: {ctrl}")
    require_room_for_numbered_saves(
        process, run["run_dir"], run["name"], expected_step,
        process["train"]["steps"], process["save"]["save_every"],
    )
    summary, pairs = prepare()
    if verify_model_weights:
        verify_weights(run["models_root"])
    check(point_dir / "data", summary, pairs)
    run["resume_point"] = str(point_dir)
    run["resume_step"] = expected_step
    return config, run


def prepare_continue_4000(verify_model_weights=True):
    """Check an isolated resume from the sealed step-1400 point. Does not train."""
    return prepare_isolated_resume(
        "continue-4000", LATEST_SAVED_STEP, require_extend_schedule, verify_model_weights,
    )


def scheduled_numbered_saves(resume_step, total_steps, every):
    # The trainer saves inside range(resume_step, total_steps) and skips the resume step.
    # The final step overwrites the unnumbered file, so it is not in this list.
    return [
        step for step in range(resume_step, total_steps)
        if step != resume_step and every and step % every == 0
    ]


def require_room_for_numbered_saves(process, run_dir, name, resume_step, total_steps, every):
    existing = [path for path in run_dir.glob(f"{name}_*.safetensors") if path.is_file()]
    existing_steps = set()
    prefix_len = len(name) + 1
    for path in existing:
        token = path.stem[prefix_len:]
        if token.isdigit():
            existing_steps.add(int(token))
    future = [
        step for step in scheduled_numbered_saves(resume_step, total_steps, every)
        if step not in existing_steps
    ]
    required = len(existing) + len(future)
    keep = process["save"]["max_step_saves_to_keep"]
    if keep < required:
        raise ValueError(
            f"max_step_saves_to_keep is {keep}; {len(existing)} numbered checkpoints "
            f"are on disk and {len(future)} new numbered saves still have to fit"
        )


def require_continue_10000_schedule(process):
    train = process["train"]
    if train["steps"] != CONTINUE_10000_STEPS or train.get("start_step") is not None:
        raise ValueError(
            f"{STOPS} continue-10000 plan must request {CONTINUE_10000_STEPS} steps and leave the resume step in the checkpoint"
        )
    if (
        process["save"]["save_every"] != CONTINUE_10000_SAVE_EVERY
        or process["sample"]["sample_every"] != CONTINUE_10000_SAMPLE_EVERY
    ):
        raise ValueError(f"{STOPS} continue-10000 plan must save and sample every {CONTINUE_10000_SAVE_EVERY} steps")


def sample_control_allowed(path):
    resolved = Path(path).resolve()
    if not resolved.is_file():
        return False
    text = resolved.as_posix().lower()
    roots = (
        (ROOT / "data" / "classic").resolve().as_posix().lower(),
        (ROOT / "data" / "train_edit_v3" / "control").resolve().as_posix().lower(),
    )
    return any(text == root or text.startswith(root + "/") for root in roots)


def prepare_continue_10000(verify_model_weights=True):
    """Check an isolated resume from the sealed step-4000 point. Does not train."""
    return prepare_isolated_resume(
        "continue-10000", CONTINUE_10000_RESUME_STEP, require_continue_10000_schedule,
        verify_model_weights,
    )


def run_training(config_path, run_dir, phase, env):
    log = run_dir / f"{phase}.log"
    with (run_dir / f"{phase}_vram.csv").open("w") as telemetry:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total",
             "--format=csv,nounits", "--loop-ms=1000"],
            stdout=telemetry,
            stderr=subprocess.STDOUT,
        )
        try:
            subprocess.run(
                [sys.executable, str(TOOLKIT / "run.py"), str(config_path),
                 "--log", str(log)],
                cwd=TOOLKIT,
                env=env,
                check=True,
            )
        finally:
            monitor.terminate()
            monitor.wait()


def materialize_resume(run):
    point = run.get("resume_point")
    if not point:
        return
    record = verify_resume_point(point, run["resume_step"])
    run_dir = run["run_dir"]
    if run_dir.exists() and any(run_dir.glob("*.safetensors")):
        raise ValueError(f"isolated run already contains weights: {run_dir}")
    point = Path(point)
    place_file(point / record["weights"], run_dir / f"{run['name']}.safetensors", copy=True)
    place_file(point / record["optimizer"], run_dir / "optimizer.pt", copy=True)
    copy_tree(point / "data", run["input_dir"])


def launch(phase, config, run):
    materialize_resume(run)
    run_dir = run["run_dir"]
    name = run["name"]
    if phase == "continue-approved":
        checkpoint = run_dir / f"{name}.safetensors"
        approved = run["training_dir"] / f"{name}_approved_step100.safetensors"
        if approved.exists():
            if not cmp(checkpoint, approved, shallow=False):
                raise ValueError(f"The archived step-100 weights differ from {checkpoint}")
        else:
            with TemporaryDirectory(dir=run["training_dir"]) as tmp:
                staged = Path(tmp) / approved.name
                shutil.copy2(checkpoint, staged)
                staged.rename(approved)
    use_config = run_dir / f"{phase}.yaml"
    # review and continue-approved keep the one-shot create. Continuation phases may refresh their launch file.
    if phase in {"continue-4000", "continue-10000"}:
        use_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    else:
        with use_config.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    run_training(use_config, run_dir, phase, run["env"])
    verify_checkpoint(run_dir, config, run["process"]["train"]["steps"])
    if phase == "review":
        print(f"Review the step-100 PNGs in {run_dir / 'samples'} before continuing.")


def run_phase(phase):
    if phase == "continue-4000":
        config, run = prepare_continue_4000()
        launch(phase, config, run)
        return
    if phase == "continue-10000":
        config, run = prepare_continue_10000()
        launch(phase, config, run)
        return
    config = load_config("review")
    process = config["config"]["process"][0]
    require_review_schedule(process)
    run = bind_run(config)
    if phase == "review":
        if run["run_dir"].exists():
            raise ValueError(f"Review already exists in {run['run_dir']}")
        summary, pairs = prepare()
        check(run["source_dir"], summary, pairs)
        verify_weights(run["models_root"])
        run["run_dir"].mkdir(parents=True)
        run["targets"].mkdir(parents=True)
        run["controls"].mkdir()
        for _, mural, _ in pairs:
            control = f"{mural.stem}.png"
            caption = f"{mural.stem}.txt"
            shutil.copy2(run["source_dir"] / TARGET.name / mural.name, run["targets"] / mural.name)
            shutil.copy2(run["source_dir"] / TARGET.name / caption, run["targets"] / caption)
            shutil.copy2(run["source_dir"] / CONTROL.name / control, run["controls"] / control)
        shutil.copy2(run["source_dir"] / "manifest.json", run["input_dir"] / "manifest.json")
    elif phase == "continue-approved":
        verify_checkpoint(run["run_dir"], config, REVIEW_STEPS)
        summary, pairs = prepare()
        verify_weights(run["models_root"])
        process["train"]["steps"] = TOTAL_STEPS
    else:
        raise ValueError(f"Unknown phase {phase}")
    check(run["input_dir"], summary, pairs)
    launch(phase, config, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("review", "continue-approved", "continue-4000", "continue-10000", "seal")
    )
    parser.add_argument("--step", type=int, help="numbered checkpoint to seal; does not train")
    args = parser.parse_args()
    if args.phase == "seal":
        if args.step is None:
            parser.error("seal requires --step")
        print(seal_numbered_step(args.step))
        return
    if args.step is not None:
        parser.error("--step is only valid with seal")
    with flux3_gpu_session():
        run_phase(args.phase)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
