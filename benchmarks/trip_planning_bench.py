"""Google DeepMind Natural Plan Trip Planning benchmark (offline + live).

Pure standard-library implementation.  Official English tasks are scored with
Google's ``benchmarks/data/evaluate_trip_planning.py`` helpers; no timestamps
are emitted in summaries or reports.  Live ``--run`` mode calls the official
DeepSeek chat-completions endpoint and stores only sanitized cache records.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_harness.verify.trip_solver import (
    CONFLICT_MESSAGE,
    diagnose_trip_response,
    parse_json_spec,
    parse_trip_template,
    solve_trip_spec,
    validate_trip_spec,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
QUESTIONS_PATH = DATA / "trip_questions.jsonl"
ANSWERS_PATH = DATA / "trip_answers.jsonl"
COLLOQUIAL_PATH = DATA / "trip_colloquial.jsonl"
CACHE_PATH = DATA / "caches" / "trip_deepseek.jsonl"
EVALUATOR_PATH = DATA / "evaluate_trip_planning.py"
SUMMARY_PATH = RESULTS / "trip_planning_summary.json"
REPORT_PATH = RESULTS / "trip_planning_report.md"

ENGLISH_SUBSET = "english_50"
COLLOQUIAL_SUBSET = "colloquial_30"
ENGLISH_METHODS = (
    "template_regex_oracle",
    "llm_direct",
    "llm_self_check",
    "neuro_symbolic_harness",
)
COLLOQUIAL_METHODS = (
    "template_regex_only",
    "llm_direct",
    "neuro_symbolic_harness",
)
NUM_CITY_BUCKETS = ("3-5", "6-8", "9-10")

STAGE_ALIASES = {
    "direct": "direct",
    "llm_direct": "direct",
    "self_check": "self_check",
    "llm_self_check": "self_check",
    "retry": "self_check",
    "self_reflect": "self_check",
    "extract": "extract",
    "extraction": "extract",
    "extract_spec": "extract",
    "extract_json": "extract",
    "harness_extract": "extract",
    "repair": "repair",
    "extract_repair": "repair",
    "repair_spec": "repair",
    "repair_json": "repair",
    "harness_repair": "repair",
}
SUBSET_ALIASES = {
    "english_50": ENGLISH_SUBSET,
    "english": ENGLISH_SUBSET,
    "official_english_50": ENGLISH_SUBSET,
    "colloquial_30": COLLOQUIAL_SUBSET,
    "colloquial": COLLOQUIAL_SUBSET,
    "chinese_30": COLLOQUIAL_SUBSET,
    "colloquial_chinese_30": COLLOQUIAL_SUBSET,
}

_OFFICIAL_EVAL_MODULE = None
_CACHE_LOCK = threading.Lock()


# ----------------------------------------------------------------------
# Data loading and official evaluator bridge
# ----------------------------------------------------------------------
def _read_jsonl(path) -> list[dict]:
    source = Path(path)
    rows = []
    if not source.exists():
        return rows
    with source.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(
                    f"invalid JSON on line {line_no} of {source}: {exc}"
                ) from exc
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _write_jsonl(path, rows) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            stream.write("\n")


def load_english_tasks(path=None) -> list[dict]:
    rows = _read_jsonl(QUESTIONS_PATH if path is None else path)
    return sorted(rows, key=lambda row: str(row.get("key", "")))


def load_colloquial_tasks(path=None, *, auto_create: bool = True) -> list[dict]:
    source = Path(path) if path is not None else COLLOQUIAL_PATH
    if not source.exists() and auto_create:
        write_colloquial_file(source)
    rows = _read_jsonl(source)
    return sorted(rows, key=lambda row: str(row.get("key", "")))


def load_english_answers(path=None) -> dict[str, dict]:
    rows = _read_jsonl(ANSWERS_PATH if path is None else path)
    return {
        str(row["key"]): row for row in rows if "key" in row
    }


def load_answers(path=None) -> dict[str, dict]:
    return load_english_answers(path)


def _load_official_evaluator():
    global _OFFICIAL_EVAL_MODULE
    if _OFFICIAL_EVAL_MODULE is not None:
        return _OFFICIAL_EVAL_MODULE
    try:
        import absl  # noqa: F401
        import absl.app  # noqa: F401
        import absl.flags  # noqa: F401
    except Exception:
        # Pure-stdlib sys.modules shim only when absl is unavailable.
        if "absl" not in sys.modules:
            absl_mod = types.ModuleType("absl")
            app_mod = types.ModuleType("absl.app")
            flags_mod = types.ModuleType("absl.flags")

            class _Flag:
                def __init__(self, value):
                    self.value = value

            app_mod.run = lambda *args, **kwargs: None
            flags_mod.DEFINE_string = (
                lambda *args, **kwargs: _Flag(args[1] if len(args) > 1 else "")
            )
            flags_mod.DEFINE_integer = (
                lambda *args, **kwargs: _Flag(args[1] if len(args) > 1 else 0)
            )
            flags_mod.DEFINE_bool = (
                lambda *args, **kwargs: _Flag(False)
            )
            absl_mod.app = app_mod
            absl_mod.flags = flags_mod
            sys.modules.setdefault("absl", absl_mod)
            sys.modules.setdefault("absl.app", app_mod)
            sys.modules.setdefault("absl.flags", flags_mod)
    try:
        spec = importlib.util.spec_from_file_location(
            "_simon_official_trip_eval", EVALUATOR_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _OFFICIAL_EVAL_MODULE = module
        return module
    except Exception:
        # Last-resort pure-stdlib AST extraction of the official helpers.
        source = EVALUATOR_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        keep = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "absl":
                continue
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name)
                and target.id.startswith("_DATA_PATH")
                for target in node.targets
            ):
                continue
            if isinstance(
                node,
                (ast.FunctionDef, ast.Import, ast.ImportFrom),
            ):
                keep.append(node)
        namespace: dict[str, Any] = {}
        code = compile(
            ast.Module(body=keep, type_ignores=[]),
            str(EVALUATOR_PATH),
            "exec",
        )
        exec(code, namespace)
        module = types.SimpleNamespace(
            parse_response=namespace["parse_response"],
            compute_example_score=namespace["compute_example_score"],
        )
        _OFFICIAL_EVAL_MODULE = module
        return module


def official_parse_response(response):
    return _load_official_evaluator().parse_response(
        response if isinstance(response, str) else ""
    )


def official_compute_example_score(cities, durations, parsed_plan):
    return _load_official_evaluator().compute_example_score(
        cities, durations, parsed_plan
    )


def parse_response(response):
    return official_parse_response(response)


def compute_example_score(cities, durations, parsed_plan):
    return official_compute_example_score(cities, durations, parsed_plan)


def score_official_answer(answer, cities, durations) -> int:
    parsed = official_parse_response(answer or "")
    return int(official_compute_example_score(cities, durations, parsed))


# ----------------------------------------------------------------------
# Deterministic Chinese / bilingual colloquial paraphrase generator
# ----------------------------------------------------------------------
def _render_colloquial(spec: dict, ordinal: int) -> str:
    total = spec["total_days"]
    n_cities = len(spec["cities"])
    total_variants = (
        f"这次想去欧洲玩 {total} 天，总共跑 {n_cities} 个城。",
        f"计划来一趟 {total} 天的欧洲行，打卡 {n_cities} 座城市。",
        f"帮我规划 {n_cities} 个欧洲城市的 {total} 天行程。",
        f"准备去欧洲旅游 {total} 天，一共安排 {n_cities} 个城市。",
    )
    city_patterns = (
        "在 {city} 呆 {days} 天",
        "{city} 安排 {days} 天",
        "{city} 停留 {days} 天",
        "{city} 要待满 {days} 天",
    )
    footer_variants = (
        "帮我排一个完全符合上述直飞和日期约束的行程。",
        "请给出满足全部直飞和日期要求的完整行程安排。",
        "照着这些直飞航线和日期限制，安排一份完整可执行的行程。",
        "把上述城市停留天数、直飞和硬性日期都满足的行程排出来。",
    )
    cities = list(spec["cities"])
    rotate_cities = (ordinal % len(cities)) if cities else 0
    cities = cities[rotate_cities:] + cities[:rotate_cities]
    city_clause = "；".join(
        city_patterns[ordinal % len(city_patterns)].format(
            city=city["name"], days=city["days"]
        )
        for city in cities
    ) + "。"

    windows = list(spec["fixed_windows"])
    rotate_windows = (
        (ordinal % len(windows)) if windows else 0
    )
    windows = windows[rotate_windows:] + windows[:rotate_windows]
    window_words = (
        "硬性日程：",
        "必须满足的日期安排：",
        "另有固定活动时间：",
        "不可挪动的日程：",
    )
    window_clause = ""
    if windows:
        window_clause = window_words[ordinal % len(window_words)] + "；".join(
            f"第 {window['start_day']} 天到第 {window['end_day']} 天必须在 {window['city']} 参加指定活动"
            for window in windows
        ) + "。"

    flights = list(spec["direct_flights"])
    rotate_flights = (
        (ordinal % len(flights)) if flights else 0
    )
    flights = flights[rotate_flights:] + flights[:rotate_flights]
    flight_heads = (
        "飞法只坐直飞：",
        "只允许直飞航线：",
        "交通只能选直飞航班：",
        "直飞连接如下：",
    )
    flight_clause = flight_heads[ordinal % len(flight_heads)] + "；".join(
        f"{left} 和 {right} 之间有直飞"
        for left, right in flights
    ) + "。"

    blocks = {
        "total": total_variants[ordinal % len(total_variants)],
        "cities": city_clause,
        "windows": window_clause,
        "flights": flight_clause,
    }
    orders = (
        ("total", "cities", "windows", "flights"),
        ("total", "flights", "cities", "windows"),
        ("total", "windows", "flights", "cities"),
        ("cities", "total", "flights", "windows"),
    )
    ordered_keys = orders[ordinal % len(orders)]
    text = "".join(
        blocks[key] for key in ordered_keys if blocks.get(key)
    )
    text += footer_variants[ordinal % len(footer_variants)]
    return text


def build_colloquial_tasks(english_tasks, limit: int = 30) -> list[dict]:
    """Generate deterministic Chinese/bilingual colloquial paraphrases."""
    if english_tasks is None:
        tasks = load_english_tasks()
    elif isinstance(english_tasks, (str, Path)):
        tasks = load_english_tasks(english_tasks)
    elif isinstance(english_tasks, dict):
        tasks = list(english_tasks.values())
    else:
        tasks = list(english_tasks)
    tasks.sort(key=lambda row: str(row.get("key", "")))
    limit_count = len(tasks) if limit is None else int(limit)
    built = []
    for ordinal, task in enumerate(tasks[:limit_count]):
        key = str(task.get("key", ""))
        prompt = (
            task.get("prompt_0shot")
            or task.get("prompt")
            or ""
        )
        spec = parse_trip_template(prompt)
        if spec is None and isinstance(task.get("spec"), dict):
            spec = task["spec"]
        if spec is None:
            raise ValueError(
                f"cannot derive trip spec for English task {key!r}"
            )
        normalized, issue = validate_trip_spec(spec)
        if issue or normalized is None:
            raise ValueError(
                f"invalid trip spec for English task {key!r}: {issue}"
            )
        rendered = _render_colloquial(normalized, ordinal)
        if parse_trip_template(rendered) is not None:
            raise AssertionError(
                f"colloquial prompt unexpectedly matched template: {key}"
            )
        cities = "**".join(c["name"] for c in normalized["cities"])
        durations = "**".join(
            str(c["days"]) for c in normalized["cities"]
        )
        built.append(
            {
                "key": key,
                "num_cities": int(
                    task.get("num_cities")
                    or len(normalized["cities"])
                ),
                "prompt": rendered,
                "prompt_0shot": rendered,
                "spec": normalized,
                "cities": cities,
                "durations": durations,
                "source_key": key,
            }
        )
    return built


def write_colloquial_file(
    path=None, english_tasks=None, limit: int = 30
) -> list[dict]:
    rows = build_colloquial_tasks(english_tasks, limit=limit)
    target = Path(path) if path is not None else COLLOQUIAL_PATH
    _write_jsonl(target, rows)
    return rows


# ----------------------------------------------------------------------
# Cache / live DeepSeek endpoint helpers
# ----------------------------------------------------------------------
def _canonical_stage(stage):
    if not isinstance(stage, str):
        return stage
    return STAGE_ALIASES.get(stage, stage)


def _canonical_subset(subset):
    if not isinstance(subset, str):
        return ENGLISH_SUBSET
    return SUBSET_ALIASES.get(subset, subset)


def load_cache(path=None) -> dict[tuple[str, str, str], dict]:
    source = Path(path) if path is not None else CACHE_PATH
    records: dict[tuple[str, str, str], dict] = {}
    for row in _read_jsonl(source):
        key = row.get("key")
        stage = _canonical_stage(row.get("stage"))
        subset = _canonical_subset(row.get("subset", ENGLISH_SUBSET))
        if isinstance(key, str) and isinstance(stage, str):
            records[(subset, key, stage)] = row
    return records


def _cache_record(records, subset, key, stage):
    record = records.get((subset, key, stage))
    return record if isinstance(record, dict) else None


def _cache_answer(records, subset, key, stage) -> str:
    record = _cache_record(records, subset, key, stage)
    if record is None:
        return ""
    answer = record.get("answer")
    return answer if isinstance(answer, str) else ""


class ModelConfig(dict):
    """Configuration mapping with attribute access and redacted repr."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            aliases = {
                "deepseek_api_key": "api_key",
                "DEEPSEEK_API_KEY": "api_key",
                "deepseek_model": "model",
                "DEEPSEEK_MODEL": "model",
                "deepseek_base_url": "base_url",
                "DEEPSEEK_BASE_URL": "base_url",
            }
            alias = aliases.get(name)
            if alias is not None and alias in self:
                return self[alias]
            raise AttributeError(name) from exc

    def __repr__(self):
        safe = dict(self)
        if "api_key" in safe:
            safe["api_key"] = "***"
        return f"ModelConfig({safe!r})"


def _extract_config_fields(value: Any, _depth: int = 0) -> dict:
    found: dict[str, Any] = {}
    if value is None or _depth > 3:
        return found
    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
            bytes,
            list,
            tuple,
            set,
            frozenset,
            types.ModuleType,
            type,
        ),
    ):
        return found
    keys_map = {
        "api_key": ("api_key", "deepseek_api_key", "DEEPSEEK_API_KEY", "key"),
        "model": ("model", "deepseek_model", "model_name", "DEEPSEEK_MODEL"),
        "base_url": (
            "base_url",
            "deepseek_base_url",
            "api_base",
            "base",
            "DEEPSEEK_BASE_URL",
        ),
    }
    if isinstance(value, dict):
        for canonical, aliases in keys_map.items():
            for alias in aliases:
                if alias in value and value[alias]:
                    found.setdefault(canonical, str(value[alias]))
        for nested in value.values():
            if isinstance(nested, dict) or (
                nested is not None
                and not isinstance(
                    nested,
                    (
                        str,
                        int,
                        float,
                        bool,
                        bytes,
                        list,
                        tuple,
                        set,
                        frozenset,
                        types.ModuleType,
                        type,
                    ),
                )
                and not callable(nested)
            ):
                sub = _extract_config_fields(nested, _depth + 1)
                for key, item in sub.items():
                    found.setdefault(key, item)
        return found
    for canonical, aliases in keys_map.items():
        for alias in aliases:
            attr = getattr(value, alias, None)
            if attr:
                found.setdefault(canonical, str(attr))
    for attr_name in dir(value):
        if attr_name.startswith("__"):
            continue
        try:
            nested = getattr(value, attr_name)
        except Exception:
            continue
        if callable(nested):
            continue
        if isinstance(
            nested,
            (
                types.ModuleType,
                type,
                str,
                int,
                float,
                bool,
                bytes,
                list,
                tuple,
                set,
                frozenset,
            ),
        ):
            continue
        if hasattr(nested, "__dict__") or isinstance(nested, dict):
            sub = _extract_config_fields(nested, _depth + 1)
            for key, item in sub.items():
                found.setdefault(key, item)
    return found


def _load_app_config(simon_root) -> dict:
    root = Path(simon_root)
    candidates = (
        root / "app" / "config.py",
        root / "app" / "config" / "__init__.py",
        root / "app" / "config" / "settings.py",
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        added = str(root)
        sys.path.insert(0, added)
        try:
            module_name = "_simon_trip_app_config"
            spec = importlib.util.spec_from_file_location(
                module_name, candidate
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            finally:
                sys.modules.pop(module_name, None)
            settings = getattr(module, "settings", None)
            if settings is None:
                settings = types.SimpleNamespace(
                    **{
                        name: value
                        for name, value in vars(module).items()
                        if not name.startswith("__")
                        and not isinstance(value, types.ModuleType)
                    }
                )
            fields = _extract_config_fields(settings)
            if fields.get("api_key"):
                return fields
        except Exception:
            continue
        finally:
            try:
                sys.path.remove(added)
            except ValueError:
                pass
    json_path = root / "simon_config.json"
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            fields = _extract_config_fields(data)
            if fields.get("api_key"):
                return fields
        except Exception:
            pass
    for filename in ("simon_config.py", "config.py"):
        path = root / filename
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                f"_simon_trip_cfg_{filename.replace('.', '_')}", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            namespace = types.SimpleNamespace(
                **{
                    name: value
                    for name, value in vars(module).items()
                    if not name.startswith("__")
                    and not isinstance(value, types.ModuleType)
                }
            )
            fields = _extract_config_fields(namespace)
            if fields.get("api_key"):
                return fields
        except Exception:
            continue
    return {}


def config(simon_root=None) -> ModelConfig:
    """Load DeepSeek endpoint config from env or app.config.settings."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    model = os.environ.get("DEEPSEEK_MODEL", "").strip()
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "").strip()
    if simon_root is not None:
        fields = _load_app_config(simon_root)
        if not api_key:
            api_key = fields.get("api_key", "")
        if not model:
            model = fields.get("model", "")
        if not base_url:
            base_url = fields.get("base_url", "")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not configured; no network call was made"
        )
    return ModelConfig(
        api_key=api_key,
        base_url=base_url or "https://api.deepseek.com",
        model=model or "deepseek-flash",
    )


load_config = config


def _redact(text: str, secret: str) -> str:
    if secret:
        return text.replace(secret, "***")
    return text


def call_deepseek(cfg, prompt: str, timeout: int = 90) -> dict:
    api_key = cfg["api_key"]
    model = cfg.get("model") or "deepseek-flash"
    base_url = cfg.get("base_url") or "https://api.deepseek.com"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 4096,
        "thinking": {"type": "disabled"},
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_text = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = str(exc)
        raise RuntimeError(
            _redact(
                f"DeepSeek HTTP {exc.code}: {detail[:300]}",
                api_key,
            )
        ) from None
    except Exception as exc:
        raise RuntimeError(
            _redact(
                f"DeepSeek request failed: {exc}",
                api_key,
            )
        ) from None
    seconds = round(time.perf_counter() - started, 3)
    try:
        data = json.loads(raw_text)
    except Exception as exc:
        raise RuntimeError(
            _redact(f"invalid DeepSeek JSON response: {exc}", api_key)
        ) from None
    choices = data.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = (
        first.get("message")
        if isinstance(first.get("message"), dict)
        else {}
    )
    answer = message.get("content") or ""
    finish = first.get("finish_reason") or ""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    response_model = data.get("model") or model
    return {
        "answer": str(answer),
        "finish": str(finish),
        "usage": usage,
        "seconds": seconds,
        "model": str(response_model),
    }


EXTRACT_INSTRUCTIONS = (
    "Extract the trip planning constraints from the user request as strict JSON only. "
    "Use exactly these keys: total_days (integer), cities (array of objects with "
    "name string and days positive integer), direct_flights (array of [city_a, city_b] "
    "undirected direct-flight pairs), fixed_windows (array of objects with city, "
    "start_day, end_day integers). Return only the JSON object, with no markdown or prose."
)
DIRECT_FORMAT_HINT = (
    "Output the final trip plan concisely using EXACTLY this format "
    "(no extra commentary or alternative plans):\n"
    "Here is the trip plan for visiting the N European cities for T days:\n\n"
    "**Day 1-X:** Arriving in CityA and visit CityA for D days.\n"
    "**Day X:** Fly from CityA to CityB.\n"
    "**Day X-Y:** Visit CityB for D2 days."
)
SELF_CHECK_INSTRUCTION = (
    "Double-check all total days, city durations, direct flight connections, and "
    "fixed day windows, then output ONLY the complete corrected trip plan in the "
    "exact same format:\n"
    "Here is the trip plan for visiting the N European cities for T days:\n\n"
    "**Day 1-X:** Arriving in CityA and visit CityA for D days.\n"
    "**Day X:** Fly from CityA to CityB.\n"
    "**Day X-Y:** Visit CityB for D2 days."
)


def _extract_spec_issue(extract_answer: str):
    raw_obj, parse_issue = parse_json_spec(extract_answer)
    if parse_issue or raw_obj is None:
        return None, parse_issue or "empty extraction response"
    normalized, issue = validate_trip_spec(raw_obj)
    return normalized, issue


def _sanitize_usage(usage: Any) -> dict:
    if not isinstance(usage, dict):
        return {}
    clean = {}
    for key, value in usage.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            clean[str(key)] = value
        elif isinstance(value, dict):
            nested = _sanitize_usage(value)
            clean[str(key)] = nested
    return clean


def _append_cache_record(path, record: dict) -> None:
    allowed = {
        "subset",
        "key",
        "stage",
        "requested",
        "model",
        "answer",
        "finish",
        "usage",
        "seconds",
    }
    payload = {
        "subset": str(record.get("subset", "")),
        "key": str(record.get("key", "")),
        "stage": str(record.get("stage", "")),
        "requested": str(record.get("requested", "")),
        "model": str(record.get("model", "")),
        "answer": str(record.get("answer", "")),
        "finish": str(record.get("finish", "")),
        "usage": _sanitize_usage(record.get("usage")),
        "seconds": float(record.get("seconds", 0.0) or 0.0),
    }
    assert set(payload) == allowed
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        stream.write("\n")


def run_live(
    simon_root=None,
    *,
    questions_path=None,
    answers_path=None,
    colloquial_path=None,
    cache_path=None,
    limit=None,
    max_workers: int = 4,
    timeout: int = 60,
) -> dict:
    """Call DeepSeek for missing cache rows, resume-safely."""
    cfg = config(simon_root)
    english_tasks = load_english_tasks(questions_path)
    colloquial_tasks = load_colloquial_tasks(colloquial_path)
    if limit is not None:
        english_tasks = english_tasks[: int(limit)]
        colloquial_tasks = colloquial_tasks[: int(limit)]
    cache_file = Path(cache_path) if cache_path is not None else CACHE_PATH
    records = load_cache(cache_file)
    requested_model = cfg.get("model") or "deepseek-flash"

    def get_record(subset, key, stage):
        with _CACHE_LOCK:
            return _cache_record(records, subset, key, stage)

    def call_stage(subset, key, stage, prompt):
        existing = get_record(subset, key, stage)
        if existing is not None:
            return existing
        result = call_deepseek(cfg, prompt, timeout=timeout)
        record = {
            "subset": subset,
            "key": key,
            "stage": stage,
            "requested": requested_model,
            "model": result.get("model") or requested_model,
            "answer": result.get("answer") or "",
            "finish": result.get("finish") or "",
            "usage": _sanitize_usage(result.get("usage")),
            "seconds": float(result.get("seconds", 0.0) or 0.0),
        }
        with _CACHE_LOCK:
            _append_cache_record(cache_file, record)
            records[(subset, key, stage)] = record
        return record

    def process_case(subset, task):
        key = str(task.get("key", ""))
        prompt = (
            task.get("prompt_0shot")
            or task.get("prompt")
            or ""
        )
        direct_prompt = f"{prompt}\n\n{DIRECT_FORMAT_HINT}"
        direct = call_stage(subset, key, "direct", direct_prompt)
        if subset == ENGLISH_SUBSET:
            self_prompt = (
                f"{prompt}\n\nYour previous answer:\n{direct.get('answer', '')}"
                f"\n\n{SELF_CHECK_INSTRUCTION}"
            )
            call_stage(subset, key, "self_check", self_prompt)
        extract_prompt = f"{prompt}\n\n{EXTRACT_INSTRUCTIONS}"
        extract = call_stage(subset, key, "extract", extract_prompt)
        normalized, issue = _extract_spec_issue(
            str(extract.get("answer", ""))
        )
        if issue or normalized is None:
            if get_record(subset, key, "repair") is None:
                repair_prompt = (
                    f"{extract_prompt}\n\nPrevious extraction:\n"
                    f"{extract.get('answer', '')}\n\nValidator feedback:\n"
                    f"{issue or 'invalid trip_spec'}\n\n"
                    "Return only the corrected strict JSON trip_spec."
                )
                call_stage(subset, key, "repair", repair_prompt)

    work = [
        (ENGLISH_SUBSET, task) for task in english_tasks
    ] + [
        (COLLOQUIAL_SUBSET, task) for task in colloquial_tasks
    ]
    if work:
        with ThreadPoolExecutor(
            max_workers=max(1, min(int(max_workers), len(work)))
        ) as pool:
            futures = [
                pool.submit(process_case, subset, task)
                for subset, task in work
            ]
            for future in futures:
                future.result()
    return load_cache(cache_file)


# ----------------------------------------------------------------------
# Scoring / statistics / offline evaluation
# ----------------------------------------------------------------------
def _num_city_bucket(num_cities: int) -> str:
    if num_cities <= 5:
        return "3-5"
    if num_cities <= 8:
        return "6-8"
    return "9-10"


def mcnemar_exact_p(b: int, c: int) -> float:
    if (
        not isinstance(b, int)
        or isinstance(b, bool)
        or not isinstance(c, int)
        or isinstance(c, bool)
        or b < 0
        or c < 0
    ):
        raise ValueError("b and c must be non-negative integers")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


mcnemar_p_value = mcnemar_exact_p


def paired_mcnemar(scores_a, scores_b) -> dict:
    if isinstance(scores_a, dict) and isinstance(scores_b, dict):
        keys = sorted(set(scores_a) | set(scores_b))
        pairs = [
            (bool(scores_a.get(key)), bool(scores_b.get(key)))
            for key in keys
        ]
    else:
        left = list(scores_a)
        right = list(scores_b)
        if len(left) != len(right):
            raise ValueError("paired score lists must have equal length")
        pairs = [(bool(a), bool(b)) for a, b in zip(left, right)]
    b = sum(1 for a, other in pairs if a and not other)
    c = sum(1 for a, other in pairs if not a and other)
    return {
        "a_only": b,
        "b_only": c,
        "b": b,
        "c": c,
        "discordant": b + c,
        "p_value": mcnemar_exact_p(b, c),
    }


def _round(value: float) -> float:
    result = round(float(value), 12)
    return 0.0 if result == 0 else result


def _ground_truth(task: dict, answers: dict[str, dict]):
    key = str(task.get("key", ""))
    answer_row = answers.get(key, {})
    cities = answer_row.get("cities") or task.get("cities")
    durations = answer_row.get("durations") or task.get("durations")
    spec = task.get("spec")
    if (not cities or not durations) and isinstance(spec, dict):
        spec_cities = spec.get("cities") or []
        if spec_cities:
            cities = cities or "**".join(
                str(item.get("name", "")) for item in spec_cities
            )
            durations = durations or "**".join(
                str(item.get("days", "")) for item in spec_cities
            )
    if (not cities or not durations):
        parsed_spec = parse_trip_template(
            task.get("prompt_0shot") or task.get("prompt") or ""
        )
        if parsed_spec:
            cities = "**".join(
                c["name"] for c in parsed_spec["cities"]
            )
            durations = "**".join(
                str(c["days"]) for c in parsed_spec["cities"]
            )
    num_cities = task.get("num_cities")
    if not num_cities:
        num_cities = len([x for x in str(cities or "").split("**") if x])
    return str(cities or ""), str(durations or ""), int(num_cities)


def _evaluate_method_rows(
    subset: str,
    method: str,
    tasks: list[dict],
    answers: dict[str, dict],
    records: dict,
) -> list[dict]:
    rows = []
    for task in tasks:
        key = str(task.get("key", ""))
        prompt = (
            task.get("prompt_0shot")
            or task.get("prompt")
            or ""
        )
        cities, durations, num_cities = _ground_truth(task, answers)
        bucket = _num_city_bucket(num_cities)
        spec_valid = None
        initial_spec_valid = None
        repair_used = False
        spec_issue = ""
        answer = ""
        extra_record = None
        if method in ("template_regex_oracle", "template_regex_only"):
            parsed_spec = parse_trip_template(prompt)
            spec_valid = False
            initial_spec_valid = False
            if parsed_spec is not None:
                normalized, issue = validate_trip_spec(parsed_spec)
                if normalized is not None and not issue:
                    spec_valid = True
                    initial_spec_valid = True
                    try:
                        answer = solve_trip_spec(normalized)[
                            "formatted_plan"
                        ]
                    except ValueError as exc:
                        spec_issue = str(exc)
                else:
                    spec_issue = issue
        elif method == "llm_direct":
            extra_record = _cache_record(
                records, subset, key, "direct"
            )
            answer = _cache_answer(records, subset, key, "direct")
        elif method == "llm_self_check":
            extra_record = _cache_record(
                records, subset, key, "self_check"
            )
            answer = _cache_answer(records, subset, key, "self_check")
        elif method == "neuro_symbolic_harness":
            extract_record = _cache_record(
                records, subset, key, "extract"
            )
            extract_answer = _cache_answer(
                records, subset, key, "extract"
            )
            normalized, issue = _extract_spec_issue(extract_answer)
            initial_spec_valid = (
                normalized is not None and not issue
            )
            final_normalized = normalized
            final_issue = issue
            if not initial_spec_valid:
                repair_record = _cache_record(
                    records, subset, key, "repair"
                )
                if repair_record is not None:
                    repair_used = True
                    repair_answer = _cache_answer(
                        records, subset, key, "repair"
                    )
                    final_normalized, final_issue = _extract_spec_issue(
                        repair_answer
                    )
                else:
                    final_normalized = None
            spec_valid = (
                final_normalized is not None and not final_issue
            )
            if spec_valid and final_normalized is not None:
                try:
                    answer = solve_trip_spec(final_normalized)[
                        "formatted_plan"
                    ]
                except ValueError as exc:
                    spec_valid = False
                    spec_issue = str(exc)
            else:
                spec_issue = final_issue or "extraction validation failed"
            if extract_record is not None:
                extra_record = extract_record
        solved = score_official_answer(answer, cities, durations)
        parsed = official_parse_response(answer or "")
        rows.append(
            {
                "subset": subset,
                "method": method,
                "key": key,
                "num_cities": num_cities,
                "bucket": bucket,
                "cities": cities,
                "durations": durations,
                "answer": answer,
                "solved": solved,
                "format_ok": bool(parsed),
                "spec_valid": spec_valid,
                "initial_spec_valid": initial_spec_valid,
                "repair_used": bool(repair_used),
                "spec_issue": spec_issue,
                "cache_record": extra_record,
            }
        )
    return rows


def _summarize_method(
    subset: str,
    method: str,
    rows: list[dict],
    n_total: int,
) -> dict:
    method_rows = [row for row in rows if row["method"] == method]
    solved = sum(int(row["solved"]) for row in method_rows)
    format_ok = sum(1 for row in method_rows if row["format_ok"])
    spec_defined = method in (
        "template_regex_oracle",
        "template_regex_only",
        "neuro_symbolic_harness",
    )
    spec_valid_count = sum(
        1 for row in method_rows if row.get("spec_valid") is True
    )
    initial_spec_valid_count = sum(
        1
        for row in method_rows
        if row.get("initial_spec_valid") is True
    )
    repair_used_count = sum(
        1 for row in method_rows if row.get("repair_used") is True
    )
    bucket_map = {}
    for bucket in NUM_CITY_BUCKETS:
        bucket_rows = [
            row for row in method_rows if row["bucket"] == bucket
        ]
        bucket_solved = sum(
            int(row["solved"]) for row in bucket_rows
        )
        bucket_map[bucket] = {
            "n": len(bucket_rows),
            "solved": bucket_solved,
            "solve_rate": _round(
                bucket_solved / len(bucket_rows)
                if bucket_rows
                else 0.0
            ),
        }
    n = len(method_rows)
    return {
        "subset": subset,
        "method": method,
        "n": n,
        "solved": solved,
        "correct": solved,
        "solve_rate": _round(solved / n if n else 0.0),
        "format_ok": format_ok,
        "format_ok_rate": _round(format_ok / n if n else 0.0),
        "spec_valid_count": (
            spec_valid_count if spec_defined else None
        ),
        "spec_valid_rate": (
            _round(spec_valid_count / n if n else 0.0)
            if spec_defined
            else None
        ),
        "initial_spec_valid_count": (
            initial_spec_valid_count if spec_defined else None
        ),
        "initial_spec_valid_rate": (
            _round(initial_spec_valid_count / n if n else 0.0)
            if spec_defined
            else None
        ),
        "repair_used_count": (
            repair_used_count if method == "neuro_symbolic_harness" else 0
        ),
        "by_num_cities": bucket_map,
        "num_cities_breakdown": bucket_map,
    }


def _scores_by_key(rows: list[dict], method: str) -> dict[str, int]:
    return {
        row["key"]: int(row["solved"])
        for row in rows
        if row["method"] == method
    }


def _build_subset_result(
    subset: str,
    methods: tuple[str, ...],
    tasks: list[dict],
    answers: dict[str, dict],
    records: dict,
) -> tuple[dict, list[dict]]:
    all_rows = []
    for method in methods:
        all_rows.extend(
            _evaluate_method_rows(
                subset, method, tasks, answers, records
            )
        )
    method_summaries = {
        method: _summarize_method(
            subset, method, all_rows, len(tasks)
        )
        for method in methods
    }
    bucket_totals = {}
    for bucket in NUM_CITY_BUCKETS:
        bucket_rows = [
            row
            for row in all_rows
            if row["method"] == methods[0]
            and row["bucket"] == bucket
        ]
        bucket_totals[bucket] = len(bucket_rows)
    mcnemar = {}
    if "neuro_symbolic_harness" in methods:
        neuro_scores = _scores_by_key(
            all_rows, "neuro_symbolic_harness"
        )
        for baseline in methods:
            if baseline == "neuro_symbolic_harness":
                continue
            mcnemar[
                f"neuro_symbolic_harness_vs_{baseline}"
            ] = paired_mcnemar(
                neuro_scores,
                _scores_by_key(all_rows, baseline),
            )
    result = {
        "subset": subset,
        "n": len(tasks),
        "methods": method_summaries,
        "by_num_cities": bucket_totals,
        "mcnemar": mcnemar,
    }
    for method_name, method_metrics in method_summaries.items():
        result[method_name] = method_metrics
    return result, all_rows


def _cache_usage_totals(records: dict) -> tuple[int, int, int]:
    count = 0
    prompt_tokens = 0
    completion_tokens = 0
    for record in records.values():
        if not isinstance(record, dict):
            continue
        count += 1
        usage = record.get("usage")
        if isinstance(usage, dict):
            try:
                prompt_tokens += int(
                    usage.get("prompt_tokens", 0) or 0
                )
                completion_tokens += int(
                    usage.get("completion_tokens", 0) or 0
                )
            except (TypeError, ValueError):
                pass
    return count, prompt_tokens, completion_tokens


def _render_report(summary: dict, records: dict) -> str:
    lines = [
        "# Natural Plan Trip Planning Benchmark (Offline)",
        "",
        "This report evaluates the official English Natural Plan trip-planning "
        "subset (50 tasks) and a deterministic Chinese/bilingual colloquial "
        "paraphrase subset (30 tasks). Scoring uses Google's official "
        "`parse_response` and `compute_example_score` exact-match logic. "
        "No timestamps are included.",
        "",
    ]
    for subset_key, title in (
        (ENGLISH_SUBSET, "English 50"),
        (COLLOQUIAL_SUBSET, "Colloquial Chinese/Bilingual 30"),
    ):
        subset = summary["subsets"][subset_key]
        lines.extend(
            [
                f"## {title}",
                "",
                "| method | solved | solve_rate | format_ok | spec_valid_rate | repair_used_count |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for method, metrics in subset["methods"].items():
            spec_rate = (
                "-"
                if metrics["spec_valid_rate"] is None
                else f"{metrics['spec_valid_rate']:.4f}"
            )
            lines.append(
                f"| {method} | {metrics['solved']}/{metrics['n']} | "
                f"{metrics['solve_rate']:.4f} | "
                f"{metrics['format_ok']}/{metrics['n']} | "
                f"{spec_rate} | {metrics['repair_used_count']} |"
            )
        lines.extend(
            [
                "",
                "By number of cities:",
                "",
                "| method | 3-5 | 6-8 | 9-10 |",
                "|---|---:|---:|---:|",
            ]
        )
        for method, metrics in subset["methods"].items():
            cells = []
            for bucket in NUM_CITY_BUCKETS:
                info = metrics["by_num_cities"][bucket]
                cells.append(f"{info['solved']}/{info['n']}")
            lines.append(
                f"| {method} | " + " | ".join(cells) + " |"
            )
        lines.extend(["", "McNemar exact two-sided tests:"])
        for name, comparison in subset["mcnemar"].items():
            lines.append(
                f"- {name}: b={comparison['b']}, c={comparison['c']}, "
                f"p={comparison['p_value']:.6g}"
            )
        lines.append("")
    cache_count, prompt_tokens, completion_tokens = _cache_usage_totals(
        records
    )
    lines.extend(
        [
            "## Inference Cache",
            "",
            f"cache records: {cache_count}; prompt tokens: {prompt_tokens}; "
            f"completion tokens: {completion_tokens}. Offline outputs contain "
            "no timestamps.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_outputs(summary: dict, summary_path, report_path, records):
    summary_target = Path(summary_path)
    report_target = Path(report_path)
    summary_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    summary_target.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report_target.write_text(
        _render_report(summary, records),
        encoding="utf-8",
        newline="\n",
    )


def offline_evaluate(
    questions_path=None,
    answers_path=None,
    colloquial_path=None,
    cache_path=None,
    summary_path=None,
    report_path=None,
) -> dict:
    english_tasks = load_english_tasks(questions_path)
    if (
        colloquial_path is not None
        and not Path(colloquial_path).exists()
    ):
        write_colloquial_file(
            colloquial_path,
            english_tasks,
            limit=min(30, len(english_tasks)),
        )
    colloquial_tasks = load_colloquial_tasks(colloquial_path)
    answers = load_english_answers(answers_path)
    records = load_cache(cache_path)
    english_result, english_rows = _build_subset_result(
        ENGLISH_SUBSET,
        ENGLISH_METHODS,
        english_tasks,
        answers,
        records,
    )
    colloquial_result, colloquial_rows = _build_subset_result(
        COLLOQUIAL_SUBSET,
        COLLOQUIAL_METHODS,
        colloquial_tasks,
        answers,
        records,
    )
    cache_count, prompt_tokens, completion_tokens = (
        _cache_usage_totals(records)
    )
    summary = {
        "meta": {
            "benchmark": "natural_plan_trip_planning",
            "english_total": len(english_tasks),
            "colloquial_total": len(colloquial_tasks),
            "n_total": len(english_tasks) + len(colloquial_tasks),
            "subsets": [ENGLISH_SUBSET, COLLOQUIAL_SUBSET],
            "city_buckets": list(NUM_CITY_BUCKETS),
            "cache_records": cache_count,
            "cache_prompt_tokens": prompt_tokens,
            "cache_completion_tokens": completion_tokens,
            "notes": [
                "Official English tasks are from Google DeepMind Natural Plan Trip Planning (50 tasks).",
                "Colloquial subset contains 30 deterministic Chinese/bilingual paraphrases generated from the first 30 official tasks sorted by key.",
                "Scoring uses Google's official trip_planning evaluator exact-match logic.",
                "All outputs are deterministic and contain no timestamps.",
            ],
        },
        "subsets": {
            ENGLISH_SUBSET: english_result,
            COLLOQUIAL_SUBSET: colloquial_result,
        },
        "mcnemar": {
            ENGLISH_SUBSET: english_result["mcnemar"],
            COLLOQUIAL_SUBSET: colloquial_result["mcnemar"],
        },
        "methods": {
            ENGLISH_SUBSET: english_result["methods"],
            COLLOQUIAL_SUBSET: colloquial_result["methods"],
        },
        # Convenience aliases for direct subset access.
        ENGLISH_SUBSET: english_result,
        COLLOQUIAL_SUBSET: colloquial_result,
    }
    _write_outputs(
        summary,
        summary_path if summary_path is not None else SUMMARY_PATH,
        report_path if report_path is not None else REPORT_PATH,
        records,
    )
    return summary


def run_offline(**kwargs) -> dict:
    return offline_evaluate(**kwargs)


def write_summary(
    summary_path=None,
    report_path=None,
    summary=None,
    **kwargs,
) -> dict:
    target_summary = (
        summary_path if summary_path is not None else SUMMARY_PATH
    )
    target_report = (
        report_path if report_path is not None else REPORT_PATH
    )
    if summary is not None:
        records = load_cache(kwargs.pop("cache_path", None))
        _write_outputs(
            summary, target_summary, target_report, records
        )
        return summary
    return offline_evaluate(
        summary_path=target_summary,
        report_path=target_report,
        **kwargs,
    )


build_colloquial_cases = build_colloquial_tasks
load_questions = load_english_tasks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-colloquial",
        action="store_true",
        help="generate benchmarks/data/trip_colloquial.jsonl offline",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="run live DeepSeek inference for missing cache rows",
    )
    parser.add_argument(
        "--simon",
        default=None,
        help="optional simon project root containing app.config.settings",
    )
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--answers", default=str(ANSWERS_PATH))
    parser.add_argument("--colloquial", default=str(COLLOQUIAL_PATH))
    parser.add_argument("--cache", default=str(CACHE_PATH))
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)

    if args.prepare_colloquial:
        rows = write_colloquial_file(
            args.colloquial, limit=30 if args.limit is None else args.limit
        )
        print(
            f"prepared colloquial tasks: {len(rows)} -> {args.colloquial}"
        )
    if args.run:
        run_live(
            args.simon,
            questions_path=args.questions,
            answers_path=args.answers,
            colloquial_path=args.colloquial,
            cache_path=args.cache,
            limit=args.limit,
            max_workers=args.max_workers,
            timeout=args.timeout,
        )
    summary = offline_evaluate(
        questions_path=args.questions,
        answers_path=args.answers,
        colloquial_path=args.colloquial,
        cache_path=args.cache,
        summary_path=args.summary,
        report_path=args.report,
    )
    english = summary["subsets"][ENGLISH_SUBSET]["methods"]
    colloquial = summary["subsets"][COLLOQUIAL_SUBSET]["methods"]
    print(
        "trip_planning: "
        f"english template {english['template_regex_oracle']['solved']}/"
        f"{english['template_regex_oracle']['n']}; "
        f"english neuro {english['neuro_symbolic_harness']['solved']}/"
        f"{english['neuro_symbolic_harness']['n']}; "
        f"colloquial template {colloquial['template_regex_only']['solved']}/"
        f"{colloquial['template_regex_only']['n']}; "
        f"colloquial neuro {colloquial['neuro_symbolic_harness']['solved']}/"
        f"{colloquial['neuro_symbolic_harness']['n']}"
    )
    return 0


# Generate the deterministic colloquial subset automatically if it is missing.
try:
    if not COLLOQUIAL_PATH.exists():
        write_colloquial_file(COLLOQUIAL_PATH)
except Exception:
    pass


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ENGLISH_SUBSET",
    "COLLOQUIAL_SUBSET",
    "ENGLISH_METHODS",
    "COLLOQUIAL_METHODS",
    "NUM_CITY_BUCKETS",
    "load_english_tasks",
    "load_colloquial_tasks",
    "load_english_answers",
    "load_answers",
    "build_colloquial_tasks",
    "build_colloquial_cases",
    "load_questions",
    "write_colloquial_file",
    "load_cache",
    "config",
    "load_config",
    "ModelConfig",
    "call_deepseek",
    "run_live",
    "official_parse_response",
    "official_compute_example_score",
    "parse_response",
    "compute_example_score",
    "score_official_answer",
    "mcnemar_exact_p",
    "mcnemar_p_value",
    "paired_mcnemar",
    "offline_evaluate",
    "run_offline",
    "write_summary",
    "main",
]
