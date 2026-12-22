"""Domain/scene-isolated multi-agent coordinator built on HarnessKernel."""

from __future__ import annotations

import dataclasses
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Any

from ..trace.recorder import TraceRecorder
from .arbiter import VerifiableArbiter
from .spec import AgentProposal, AgentSpec, ArbiterVerdict


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_safe(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _scenes(spec: AgentSpec) -> list[str]:
    scenes = spec.memory_scenes
    if scenes is None:
        return []
    if isinstance(scenes, str):
        return [scenes]
    return list(scenes)


def _coerce_proposals(raw: Any, spec: AgentSpec) -> list[AgentProposal]:
    if raw is None:
        return []
    if isinstance(raw, AgentProposal):
        return [raw]
    if isinstance(raw, (list, tuple)):
        result = []
        for item in raw:
            result.extend(_coerce_proposals(item, spec))
        return result
    if isinstance(raw, dict):
        allowed = {
            "agent_id",
            "domain",
            "action_tool",
            "action_args",
            "resource_slot",
            "deadline_min",
            "is_critical",
            "requires_review",
            "memory_deps",
            "certificate_ok",
            "certificate_reason",
            "hold_token",
            "confidence",
            "goal",
            "label",
        }
        values = {
            key: value for key, value in raw.items() if key in allowed
        }
        values.setdefault("agent_id", spec.agent_id)
        values.setdefault("domain", spec.domain)
        values.setdefault("action_tool", "")
        values.setdefault("action_args", {})
        values.setdefault("resource_slot", None)
        values.setdefault("deadline_min", 0)
        return [AgentProposal(**values)]
    raise TypeError(
        f"unsupported worker proposal type: {type(raw).__name__}"
    )


def _invoke_worker(
    coordinator,
    worker_fn,
    spec: AgentSpec,
    memory: dict,
    now_ts,
    scope,
    decay_half_life_days,
):
    values = {
        "spec": spec,
        "agent_spec": spec,
        "agent": spec,
        "memory": memory,
        "memories": memory,
        "memory_context": memory,
        "context": memory,
        "now_ts": now_ts,
        "now": now_ts,
        "scope": scope,
        "decay_half_life_days": decay_half_life_days,
        "decay": decay_half_life_days,
        "coordinator": coordinator,
        "kernel": coordinator.kernel,
        "registry": coordinator.registry,
    }
    fallback = (
        spec,
        memory,
        now_ts,
        decay_half_life_days,
        scope,
    )
    try:
        sig = inspect.signature(worker_fn)
    except (TypeError, ValueError):
        return worker_fn(*fallback)
    positional = []
    keyword_only = []
    has_varargs = False
    has_varkw = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            keyword_only.append(param)
        else:
            positional.append(param)
    args = []
    used_names = set()
    for index, param in enumerate(positional):
        used_names.add(param.name)
        if param.name in values:
            args.append(values[param.name])
        elif param.default is not inspect.Parameter.empty:
            args.append(param.default)
        elif index < len(fallback):
            args.append(fallback[index])
        else:
            args.append(None)
    if has_varargs and len(fallback) > len(positional):
        args.extend(fallback[len(positional):])
    kwargs = {}
    for param in keyword_only:
        used_names.add(param.name)
        if param.name in values:
            kwargs[param.name] = values[param.name]
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            kwargs[param.name] = None
    if has_varkw:
        for name in ("now_ts", "scope", "decay_half_life_days"):
            if name not in used_names and name not in kwargs:
                kwargs[name] = values[name]
    return worker_fn(*args, **kwargs)


class MultiAgentCoordinator:
    """Runs isolated workers and arbitrates proposals through HarnessKernel."""

    def __init__(
        self,
        kernel,
        registry=None,
        *,
        trace=None,
        parallel: bool = False,
    ) -> None:
        self.kernel = kernel
        self.registry = registry
        self.trace = (
            trace
            if trace is not None
            else TraceRecorder(
                session_id="coordinator", deterministic=True
            )
        )
        self.parallel = bool(parallel)
        self._memory_lock = threading.Lock()

    def _log(self, event_type: str, payload: dict, *, agent_id: str) -> None:
        if self.trace is not None:
            self.trace.record(event_type, payload, agent_id=agent_id)

    def read_agent_memory(
        self,
        spec: AgentSpec,
        now_ts=None,
        decay_half_life_days=None,
    ) -> dict:
        scenes = _scenes(spec)
        pages = {}
        priors = {}
        with self._memory_lock:
            for scene in scenes:
                page = self.kernel.wiki.query_page(
                    scene, domain=spec.domain, now_ts=now_ts
                )
                pages[scene] = _json_safe(page)
                prior = self.kernel.wiki.estimate_priors(
                    scene,
                    domain=spec.domain,
                    now_ts=now_ts,
                    decay_half_life_days=decay_half_life_days,
                )
                prior_dict = _json_safe(prior)
                prior_dict["n_episodes"] = len(prior.source_episode_ids)
                priors[scene] = prior_dict
        return {
            "agent_id": spec.agent_id,
            "role": spec.role,
            "domain": spec.domain,
            "scenes": scenes,
            "pages": pages,
            "priors": priors,
        }

    def run_workers(
        self,
        specs,
        worker_fn,
        *,
        now_ts=None,
        scope=None,
        decay_half_life_days=None,
    ) -> list[AgentProposal]:
        spec_list = list(specs or ())
        if not spec_list:
            return []

        def run_one(spec: AgentSpec) -> list[AgentProposal]:
            try:
                if scope is not None:
                    scope.check()
                memory = self.read_agent_memory(
                    spec,
                    now_ts=now_ts,
                    decay_half_life_days=decay_half_life_days,
                )
                self._log(
                    "worker_start",
                    {
                        "agent_id": spec.agent_id,
                        "role": spec.role,
                        "domain": spec.domain,
                        "scenes": _scenes(spec),
                    },
                    agent_id=spec.agent_id,
                )
                raw = _invoke_worker(
                    self,
                    worker_fn,
                    spec,
                    memory,
                    now_ts,
                    scope,
                    decay_half_life_days,
                )
                proposals = _coerce_proposals(raw, spec)
                for proposal in proposals:
                    self._log(
                        "worker_proposal",
                        _json_safe(proposal),
                        agent_id=spec.agent_id,
                    )
                return proposals
            except Exception as exc:
                message = str(exc) or type(exc).__name__
                self._log(
                    "worker_error",
                    {"agent_id": spec.agent_id, "error": message},
                    agent_id=spec.agent_id,
                )
                return []

        proposals: list[AgentProposal] = []
        if self.parallel and len(spec_list) > 1:
            workers = min(4, len(spec_list))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(run_one, spec) for spec in spec_list
                ]
                for future in futures:
                    proposals.extend(future.result())
        else:
            for spec in spec_list:
                proposals.extend(run_one(spec))
        return proposals

    def coordinate(
        self,
        specs,
        worker_fn,
        *,
        now_min: int = 0,
        now_ts=None,
        shared_busy_slots=(),
        budget: int = 64,
        scope=None,
        commit_approved: bool = False,
        decay_half_life_days=None,
    ) -> dict:
        spec_list = list(specs or ())
        spec_by_id = {spec.agent_id: spec for spec in spec_list}
        proposals = self.run_workers(
            spec_list,
            worker_fn,
            now_ts=now_ts,
            scope=scope,
            decay_half_life_days=decay_half_life_days,
        )
        arbiter = VerifiableArbiter(
            self.kernel.wiki,
            registry=self.registry,
            trace=self.trace,
        )
        report = arbiter.arbitrate(
            proposals,
            now_ts=now_ts,
            shared_busy_slots=shared_busy_slots,
        )
        committed: list[dict] = []
        alarms: list[dict] = []

        def submit_alarm(proposal: AgentProposal, requires_review: bool):
            spec = spec_by_id.get(proposal.agent_id)
            scenes = _scenes(spec) if spec is not None else []
            scene = scenes[0] if scenes else "routine"
            domain = (
                proposal.domain
                or (spec.domain if spec is not None else "general")
            )
            job = proposal.label or (
                f"{proposal.agent_id}:{proposal.action_tool}"
            )
            try:
                result = self.kernel.submit_plan(
                    job,
                    proposal.goal,
                    now_min,
                    scene=scene,
                    domain=domain,
                    budget=budget,
                    requires_review=requires_review,
                    approved=not requires_review,
                    memory_deps=proposal.memory_deps,
                    now_ts=now_ts,
                )
            except Exception as exc:
                result = {
                    "job": job,
                    "status": "alarm_error",
                    "published": False,
                    "error": str(exc) or type(exc).__name__,
                }
                self._log(
                    "coordinator_alarm_error",
                    {
                        "agent_id": proposal.agent_id,
                        "job": job,
                        "error": result["error"],
                    },
                    agent_id=proposal.agent_id,
                )
                alarms.append(
                    {
                        "agent_id": proposal.agent_id,
                        **result,
                    }
                )
                return
            alarm_summary = _json_safe(result)
            alarm_summary["agent_id"] = proposal.agent_id
            alarms.append(alarm_summary)
            self._log(
                "coordinator_alarm",
                {
                    "agent_id": proposal.agent_id,
                    "job": job,
                    "requires_review": requires_review,
                    "published": bool(result.get("published")),
                    "status": result.get("status"),
                },
                agent_id=proposal.agent_id,
            )

        for verdict in report.verdicts:
            proposal = verdict.proposal
            if proposal is None:
                continue
            if verdict.status == "approved":
                if (
                    commit_approved
                    and self.registry is not None
                    and proposal.action_tool in self.registry
                ):
                    result = self.registry.execute(
                        f"coord-{proposal.agent_id}-{len(committed) + 1}",
                        proposal.action_tool,
                        proposal.action_args or {},
                        allowed_tools=None,
                        allow_irreversible=True,
                        agent_id=proposal.agent_id,
                    )
                    committed.append(
                        {
                            "agent_id": proposal.agent_id,
                            "tool_name": result.tool_name,
                            "call_id": result.call_id,
                            "ok": result.ok,
                            "output": _json_safe(result.output),
                            "error": result.error,
                            "denied": result.denied,
                            "hold_token": result.hold_token,
                        }
                    )
                    self._log(
                        "coordinator_commit",
                        {
                            "agent_id": proposal.agent_id,
                            "tool_name": result.tool_name,
                            "ok": result.ok,
                            "error": result.error,
                        },
                        agent_id=proposal.agent_id,
                    )
                if proposal.goal is not None:
                    submit_alarm(proposal, requires_review=False)
            elif verdict.status == "awaiting_review":
                if proposal.goal is not None:
                    submit_alarm(proposal, requires_review=True)

        try:
            trace_count = len(self.trace.events())
        except Exception:
            trace_count = len(report.trace_events)
        return {
            "proposals": [_json_safe(item) for item in proposals],
            "verdicts": [_json_safe(item) for item in report.verdicts],
            "approved_count": len(report.approved),
            "collisions_prevented": report.collisions_prevented,
            "holds_rolled_back": report.holds_rolled_back,
            "committed": committed,
            "alarms": alarms,
            "trace_count": trace_count,
        }


__all__ = ["MultiAgentCoordinator"]
