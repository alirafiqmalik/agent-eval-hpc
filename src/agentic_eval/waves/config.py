"""Read and check an experiment's waves.yaml."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

import yaml

from agentic_eval.jobs import DEFAULT_CONNECTIONS, repository_root
from agentic_eval.unity import GPU_KEYS, HARDWARE_KEYS

# Benchmark, method, GPU, and prefix names become parts of run ids.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
IMPORT_PATH = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_][\w.]*")
FIELD_FILES = (".toml", ".json", ".yaml", ".yml")
TOP_KEYS = ("seed", "model", "benchmarks", "methods", "base_variant", "gpus", "phases", "campaign")
PLAN_KEYS = ("seed", "model", "benchmarks", "base_variant")
OPTIONAL_KEYS = ("verified_only", "runs", "pending_benchmarks")


def canonical(value) -> bytes:
    """Stable JSON bytes for hashes and frozen files."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode()


def sha256(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def normal(path: str | Path) -> str:
    """One spelling for a repository-relative path, so job and config paths compare equal."""
    return PurePosixPath(os.path.normpath(Path(path).as_posix())).as_posix()


@dataclass(frozen=True)
class Stratify:
    file: str
    keys: tuple[str, ...]


@dataclass(frozen=True)
class Chunks:
    kind: str  # all, lists, or random
    lists: tuple[Path, ...] = ()
    first: int = 0
    step: float = 0.0
    stratify: Stratify | None = None


@dataclass(frozen=True)
class Benchmark:
    name: str
    job: Path
    dataset: str
    chunks: Chunks
    rubric_per_stratum: int


@dataclass(frozen=True)
class Gpu:
    name: str
    connection: Path
    hardware: dict

    @property
    def gpu_name(self) -> str:
        return self.hardware["gpu_name"]

    @property
    def runner(self) -> str:
        """The runner whose connections folder holds this GPU's profile."""
        return next(
            (
                name
                for name, default in DEFAULT_CONNECTIONS.items()
                if self.connection.parent == default.parent
            ),
            "unityhpc",
        )


@dataclass(frozen=True)
class Phase:
    name: str
    covered_by: tuple[str, ...]
    run_on: str
    after: str | None
    enabled: bool


@dataclass(frozen=True)
class CampaignConfig:
    max_tasks: int
    prefix: str
    walltime_seconds: int
    target_minutes: int | None = None
    startup_seconds: int = 120


@dataclass(frozen=True)
class RunFilter:
    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()

    def allows(self, run_id: str) -> bool:
        return any(fnmatch(run_id, pattern) for pattern in self.include) and not any(
            fnmatch(run_id, pattern) for pattern in self.exclude
        )


@dataclass(frozen=True)
class WavesConfig:
    path: Path
    experiment: Path
    root: Path
    name: str
    seed: int
    model: str
    benchmarks: dict[str, Benchmark]
    methods: dict[str, str]
    base_variant: Path
    gpus: dict[str, Gpu]
    phases: tuple[Phase, ...]
    campaign: CampaignConfig
    sha256: str
    # Count only results whose hardware record says verified: true.
    verified_only: bool = False
    runs: RunFilter = RunFilter()
    pending_benchmarks: dict[str, str] = field(default_factory=dict)

    @property
    def plan_path(self) -> Path:
        return self.experiment / "waves/plan.json"

    @property
    def campaigns_path(self) -> Path:
        return self.experiment / "waves/campaigns"

    def index_path(self, cache_root: Path | None = None) -> Path:
        return (cache_root or self.root / ".cache/waves") / self.name

    def gpu_for(self, gpu_name: str | None) -> str | None:
        """The configured GPU whose hardware has this device name."""
        return next((gpu.name for gpu in self.gpus.values() if gpu.gpu_name == gpu_name), None)

    def method_for(self, agent: dict) -> str | None:
        """Agents with an import path match by path; built-in agents match by name."""
        if path := agent.get("import_path"):
            return next((name for name, value in self.methods.items() if value == path), None)
        return agent.get("name") if agent.get("name") in self.methods else None


class _Check:
    def __init__(self, source: str):
        self.source = source

    def fail(self, where: str, message: str):
        raise ValueError(f"{self.source}: {where} {message}")

    def mapping(self, value, where: str, required=None, optional=()) -> dict:
        if not isinstance(value, dict) or (required is None and not value):
            self.fail(where, "must be a nonempty mapping")
        if required is not None:
            if unknown := sorted(set(value) - {*required, *optional}, key=str):
                self.fail(where, f"has unknown keys: {', '.join(map(str, unknown))}")
            if missing := [key for key in required if key not in value]:
                self.fail(where, f"is missing {', '.join(missing)}")
        return value

    def integer(self, value, where: str, minimum: int | None = None) -> int:
        if type(value) is not int or (minimum is not None and value < minimum):
            self.fail(
                where, "must be an integer" + (f" >= {minimum}" if minimum is not None else "")
            )
        return value

    def text(self, value, where: str) -> str:
        if not isinstance(value, str) or not value:
            self.fail(where, "must be a nonempty string")
        return value

    def name(self, value, where: str) -> str:
        if not isinstance(value, str) or not NAME.fullmatch(value):
            self.fail(where, "must use only letters, digits, '.', '_' and '-'")
        return value

    def path(self, base: Path, value, where: str, root: Path, *, folder: bool = False) -> Path:
        # Normalize without resolving links, so paths keep the spelling jobs use.
        path = Path(os.path.normpath(base / self.text(value, where)))
        if not path.is_relative_to(root):
            self.fail(where, f"must be inside the repository: {value}")
        if not (path.is_dir() if folder else path.is_file()):
            self.fail(where, f"names a missing {'folder' if folder else 'file'}: {value}")
        return path


def _chunks(check: _Check, value, where: str, experiment: Path, root: Path) -> Chunks:
    kinds = check.mapping(value, where, (), ("all", "lists", "random"))
    if len(kinds) != 1:
        check.fail(where, "needs exactly one of all, lists, random")
    [(kind, setting)] = kinds.items()
    where = f"{where}.{kind}"
    if kind == "all":
        if setting is not True:
            check.fail(where, "must be true")
        return Chunks("all")
    if kind == "lists":
        if not isinstance(setting, list) or not setting:
            check.fail(where, "must be a nonempty list of task-list files")
        files = [
            check.path(experiment, item, f"{where}[{i}]", root) for i, item in enumerate(setting)
        ]
        if len(set(files)) != len(files):
            check.fail(where, "repeats a task-list file")
        return Chunks("lists", lists=tuple(files))
    random = check.mapping(setting, where, ("first", "step"), ("stratify",))
    first = check.integer(random["first"], f"{where}.first", 1)
    step = random["step"]
    if type(step) not in (int, float) or not 0 < step <= 1:
        check.fail(f"{where}.step", "must be a fraction of the benchmark in (0, 1]")
    stratify = None
    if "stratify" in random:
        entry = check.mapping(random["stratify"], f"{where}.stratify", ("keys",), ("file",))
        file = PurePosixPath(check.text(entry.get("file", "task.toml"), f"{where}.stratify.file"))
        if file.is_absolute() or ".." in file.parts or file.suffix not in FIELD_FILES:
            check.fail(f"{where}.stratify.file", "must be a .toml, .json or .yaml file in the task")
        keys = entry["keys"]
        if (
            not isinstance(keys, list)
            or not keys
            or not all(isinstance(k, str) and k for k in keys)
        ):
            check.fail(f"{where}.stratify.keys", "must be a nonempty list of field names")
        stratify = Stratify(file.as_posix(), tuple(keys))
    return Chunks("random", first=first, step=float(step), stratify=stratify)


def _phases(check: _Check, value, gpus: dict[str, Gpu]) -> tuple[Phase, ...]:
    if not isinstance(value, list) or not value:
        check.fail("phases", "must be a nonempty list")
    phases: list[Phase] = []
    for index, item in enumerate(value):
        where = f"phases[{index}]"
        entry = check.mapping(item, where, ("name", "covered_by", "run_on"), ("after", "enabled"))
        name = check.text(entry["name"], f"{where}.name")
        if any(phase.name == name for phase in phases):
            check.fail(f"{where}.name", f"repeats phase {name}")
        covered = entry["covered_by"]
        if (
            not isinstance(covered, list)
            or not covered
            or not all(isinstance(gpu, str) and gpu in gpus for gpu in covered)
            or len(set(covered)) != len(covered)
        ):
            check.fail(f"{where}.covered_by", f"must list distinct GPUs from: {', '.join(gpus)}")
        if entry["run_on"] not in covered:
            check.fail(f"{where}.run_on", "must be one of the phase's covered_by GPUs")
        after = entry.get("after")
        if after is not None and not any(phase.name == after for phase in phases):
            check.fail(f"{where}.after", "must name an earlier phase")
        enabled = entry.get("enabled", True)
        if type(enabled) is not bool:
            check.fail(f"{where}.enabled", "must be true or false")
        phases.append(Phase(name, tuple(covered), entry["run_on"], after, enabled))
    return tuple(phases)


def _run_filter(check: _Check, value) -> RunFilter:
    entry = check.mapping(value, "runs", (), ("include", "exclude"))
    patterns = {}
    for key, items in entry.items():
        where = f"runs.{key}"
        if not isinstance(items, list):
            check.fail(where, "must be a list of glob patterns")
        patterns[key] = tuple(check.text(item, f"{where}[{i}]") for i, item in enumerate(items))
    return RunFilter(**patterns)


def load_config(path: Path, experiment: Path | None = None) -> WavesConfig:
    """Load waves.yaml. Its folder is the experiment unless one is given."""
    check = _Check(Path(path).name)
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    data = check.mapping(raw, "the top level", TOP_KEYS, OPTIONAL_KEYS)
    experiment = Path(experiment or Path(path).parent).resolve()
    if not experiment.is_dir():
        raise ValueError(f"experiment folder does not exist: {experiment}")
    try:
        root = repository_root(experiment)
    except ValueError:
        raise ValueError(f"experiment folder is outside the repository: {experiment}") from None
    folders = root / "experiments"
    name = (
        experiment.relative_to(folders).as_posix()
        if experiment.is_relative_to(folders)
        else experiment.name
    )

    if type(data["seed"]) is not int:
        check.fail("seed", "must be an integer")
    model = check.text(data["model"], "model")

    benchmarks = {}
    for bench, value in check.mapping(data["benchmarks"], "benchmarks").items():
        where = f"benchmarks.{bench}"
        check.name(bench, where)
        entry = check.mapping(value, where, ("job", "dataset", "chunks"), ("rubric_per_stratum",))
        job = check.path(experiment, entry["job"], f"{where}.job", root)
        if job.parent != experiment:
            # Runs land in the job folder's output/, the only one waves reads.
            check.fail(f"{where}.job", "must sit in the experiment folder")
        dataset = check.path(root, entry["dataset"], f"{where}.dataset", root, folder=True)
        benchmarks[bench] = Benchmark(
            bench,
            job,
            dataset.relative_to(root).as_posix(),
            _chunks(check, entry["chunks"], f"{where}.chunks", experiment, root),
            check.integer(entry.get("rubric_per_stratum", 0), f"{where}.rubric_per_stratum", 0),
        )
    datasets = [benchmark.dataset for benchmark in benchmarks.values()]
    if len(set(datasets)) != len(datasets):
        check.fail("benchmarks", "must use a different dataset each")
    pending = data.get("pending_benchmarks", {})
    if not isinstance(pending, dict):
        check.fail("pending_benchmarks", "must be a mapping of benchmark names to status text")
    pending_benchmarks = {}
    for bench, status in pending.items():
        check.name(bench, "pending_benchmarks")
        if bench in benchmarks:
            check.fail("pending_benchmarks", f"also names a scheduled benchmark: {bench}")
        pending_benchmarks[bench] = check.text(status, f"pending_benchmarks.{bench}")

    methods = {}
    for method, import_path in check.mapping(data["methods"], "methods").items():
        check.name(method, f"methods.{method}")
        if not isinstance(import_path, str) or not IMPORT_PATH.fullmatch(import_path):
            check.fail(f"methods.{method}", "must be an agent import path such as module:Class")
        methods[method] = import_path
    if len(set(methods.values())) != len(methods):
        check.fail("methods", "must use a different import path each")

    base_variant = check.path(experiment, data["base_variant"], "base_variant", root)

    gpus = {}
    for gpu, value in check.mapping(data["gpus"], "gpus").items():
        where = f"gpus.{gpu}"
        check.name(gpu, where)
        entry = check.mapping(value, where, ("connection", "hardware"))
        connection = check.path(root, entry["connection"], f"{where}.connection", root)
        hardware = check.mapping(entry["hardware"], f"{where}.hardware")
        if missing := [
            key for key in (*HARDWARE_KEYS, *GPU_KEYS) if hardware.get(key) in (None, "")
        ]:
            check.fail(f"{where}.hardware", f"is missing {', '.join(missing)}")
        check.integer(hardware["gpu_count"], f"{where}.hardware.gpu_count", 1)
        check.text(hardware["gpu_name"], f"{where}.hardware.gpu_name")
        gpus[gpu] = Gpu(gpu, connection.relative_to(root), dict(hardware))
    names = [gpu.gpu_name for gpu in gpus.values()]
    if len(set(names)) != len(names):
        check.fail("gpus", "must use a different hardware.gpu_name each")

    campaign = check.mapping(
        data["campaign"],
        "campaign",
        ("max_tasks", "prefix", "walltime_seconds"),
        ("target_minutes", "startup_seconds"),
    )
    walltime = check.integer(campaign["walltime_seconds"], "campaign.walltime_seconds", 1)
    startup = check.integer(campaign.get("startup_seconds", 120), "campaign.startup_seconds", 0)
    target = None
    if "target_minutes" in campaign:
        target = check.integer(campaign["target_minutes"], "campaign.target_minutes", 3)
        if target * 60 > walltime * 0.75:
            check.fail(
                "campaign.target_minutes", "must fit within 75% of campaign.walltime_seconds"
            )
        if startup >= target * 60:
            check.fail("campaign.startup_seconds", "must be less than the target duration")
    verified_only = data.get("verified_only", False)
    if type(verified_only) is not bool:
        check.fail("verified_only", "must be true or false")
    return WavesConfig(
        path=Path(path).resolve(),
        experiment=experiment,
        root=root,
        name=name,
        seed=data["seed"],
        model=model,
        benchmarks=benchmarks,
        methods=methods,
        base_variant=base_variant,
        gpus=gpus,
        phases=_phases(check, data["phases"], gpus),
        campaign=CampaignConfig(
            check.integer(campaign["max_tasks"], "campaign.max_tasks", 1),
            check.name(campaign["prefix"], "campaign.prefix"),
            walltime,
            target,
            startup,
        ),
        sha256=sha256({key: data[key] for key in PLAN_KEYS}),
        verified_only=verified_only,
        runs=_run_filter(check, data.get("runs", {})),
        pending_benchmarks=pending_benchmarks,
    )
