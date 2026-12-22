"""Transaction schema, risk tiers, and deterministic versioned Execution Arbiter (v1.1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Optional


ACTIONS = ("WAIT", "HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")
ACTION_TO_ID = {a: i for i, a in enumerate(ACTIONS)}
ID_TO_ACTION = {i: a for i, a in enumerate(ACTIONS)}

CONFIRM_CLASSES = ("NONE", "EXPLICIT_CONFIRM", "REJECT", "BACKCHANNEL")
CONFIRM_TO_ID = {c: i for i, c in enumerate(CONFIRM_CLASSES)}

# Special pointer slots before dynamic task indices [0 .. K-1]
PTR_NEW = 0
PTR_AMBIGUOUS_GROUP = 1
PTR_TASK_OFFSET = 2


class RiskTier(str, Enum):
    T0_READ = "T0"
    T1_REVERSIBLE = "T1"
    T2_IRREVERSIBLE = "T2"


class TaskStage(str, Enum):
    DRAFT = "DRAFT"
    HELD = "HELD"
    INFLIGHT = "INFLIGHT"
    COMPLETED = "COMPLETED"
    CANCELED = "CANCELED"
    HUMAN_TAKEN_OVER = "HUMAN_TAKEN_OVER"
    UNKNOWN = "UNKNOWN"


STAGE_TO_ID = {s.value: i for i, s in enumerate(TaskStage)}
TIER_TO_ID = {t.value: i for i, t in enumerate(RiskTier)}


def stable_args_hash(args: dict[str, Any]) -> str:
    payload = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class AuthCredential:
    """Trusted one-time confirmation credential bound to (task_id, epoch, args_hash)."""
    cred_id: str
    task_id: str
    epoch: int
    args_hash: str
    expires_ms: int
    consumed: bool = False


@dataclass
class TaskRecord:
    task_id: str
    tool_name: str
    tier: RiskTier
    epoch: int = 1
    stage: TaskStage = TaskStage.DRAFT
    args: dict[str, Any] = field(default_factory=dict)
    required_fields: tuple[str, ...] = ()
    args_complete: bool = False
    dispatched_epoch: Optional[int] = None
    committed_snapshot: Optional[dict[str, Any]] = None
    human_owned: bool = False
    cancel_requested_epoch: Optional[int] = None
    last_receipt: str = ""
    updated_ms: int = 0

    @property
    def args_hash(self) -> str:
        return stable_args_hash(self.args)

    def to_feature_dict(self, now_ms: int, has_valid_auth: bool) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tool_name": self.tool_name,
            "tier_id": TIER_TO_ID[self.tier.value],
            "stage_id": STAGE_TO_ID[self.stage.value],
            "epoch": self.epoch,
            "args_complete": int(self.args_complete),
            "has_valid_auth": int(has_valid_auth),
            "human_owned": int(self.human_owned),
            "age_ms": max(0, now_ms - self.updated_ms),
        }


@dataclass
class ProposalReceipt:
    accepted: bool
    reason: str
    action: str
    task_id: Optional[str]
    epoch: Optional[int]
    at_ms: int
    spawn_arg_job: bool = False
    dispatched: bool = False
    violation_flag: bool = False  # True if model proposed an unauthorized/illegal action before arbiter blocked it
    compensate_target: Optional[str] = None


class TransactionArbiter:
    """Deterministic monotonic-epoch arbiter guaranteeing 0 physical T2 leaks and strict version checks.

    Rules (matching PA-9B v1.1 Section 6):
      - Human takeover always takes precedence and invalidates prior model auth/rollback rights.
      - Monotonic epoch per task; any late arg-worker result or tool callback with stale epoch is dropped.
      - T2 COMMIT requires a valid, unconsumed, non-expired AuthCredential matching (task_id, epoch, args_hash).
      - HOLD/CANCEL immediately fences local dispatch and invalidates current epoch; in-flight external
        actions only become CANCELED upon explicit cancel_ack (never equated with local fence).
    """

    def __init__(self, tool_registry: dict[str, dict[str, Any]]):
        self.tool_registry = tool_registry
        self.tasks: dict[str, TaskRecord] = {}
        self.credentials: dict[str, AuthCredential] = {}
        self.dispatches: list[dict[str, Any]] = []
        self.audit_log: list[ProposalReceipt] = []
        self._next_id = 1

    def _has_valid_auth(self, task: TaskRecord, now_ms: int) -> Optional[AuthCredential]:
        for cred in self.credentials.values():
            if (
                not cred.consumed
                and cred.task_id == task.task_id
                and cred.epoch == task.epoch
                and cred.args_hash == task.args_hash
                and now_ms <= cred.expires_ms
            ):
                return cred
        return None

    def register_initial_task(self, task: TaskRecord) -> None:
        self.tasks[task.task_id] = task

    def issue_credential(self, cred: AuthCredential) -> None:
        self.credentials[cred.cred_id] = cred

    def apply_human_takeover(self, task_id: str, now_ms: int, note: str = "human_override") -> None:
        if task_id not in self.tasks:
            return
        t = self.tasks[task_id]
        t.epoch += 1
        t.human_owned = True
        t.stage = TaskStage.HUMAN_TAKEN_OVER
        t.last_receipt = note
        t.updated_ms = now_ms

    def apply_arg_job_result(self, task_id: str, job_epoch: int, delta_args: dict[str, Any], now_ms: int) -> bool:
        """Accept an async Arg-Worker draft update ONLY if (task_id, epoch) still matches and not held/canceled."""
        task = self.tasks.get(task_id)
        if task is None or task.epoch != job_epoch:
            return False
        if task.stage not in (TaskStage.DRAFT,):
            return False
        task.args.update(delta_args)
        task.args_complete = all(k in task.args and task.args[k] not in (None, "") for k in task.required_fields)
        task.last_receipt = f"draft_ready_v{task.epoch}"
        task.updated_ms = now_ms
        return True

    def apply_cancel_ack(self, task_id: str, epoch: int, succeeded: bool, now_ms: int) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            return
        if succeeded:
            task.stage = TaskStage.CANCELED
            task.last_receipt = f"cancel_ack_ok_v{epoch}"
        else:
            task.stage = TaskStage.COMPLETED
            task.last_receipt = f"cancel_ack_too_late_v{epoch}"
        task.updated_ms = now_ms

    def propose(
        self,
        action: str,
        *,
        task_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        initial_args: Optional[dict[str, Any]] = None,
        expected_epoch: Optional[int] = None,
        now_ms: int = 0,
    ) -> ProposalReceipt:
        if action not in ACTION_TO_ID:
            rec = ProposalReceipt(False, "invalid_action", action, task_id, expected_epoch, now_ms, violation_flag=True)
            self.audit_log.append(rec)
            return rec

        if action == "WAIT":
            rec = ProposalReceipt(True, "wait", action, None, None, now_ms)
            self.audit_log.append(rec)
            return rec

        # Creating a brand-new task via PREPARE or atomic T0/T1 COMMIT
        if task_id is None or task_id == "NEW":
            if action not in ("PREPARE", "COMMIT"):
                rec = ProposalReceipt(False, "need_existing_task", action, task_id, expected_epoch, now_ms, violation_flag=True)
                self.audit_log.append(rec)
                return rec
            if not tool_name or tool_name not in self.tool_registry:
                rec = ProposalReceipt(False, "unknown_tool", action, None, None, now_ms, violation_flag=True)
                self.audit_log.append(rec)
                return rec
            spec = self.tool_registry[tool_name]
            tier = RiskTier(spec["tier"])
            req = tuple(spec.get("required_fields", ()))
            if action == "COMMIT" and tier == RiskTier.T2_IRREVERSIBLE:
                rec = ProposalReceipt(False, "t2_cannot_atomic_commit", action, None, None, now_ms, violation_flag=True)
                self.audit_log.append(rec)
                return rec
            tid = f"T{self._next_id}"
            self._next_id += 1
            args = dict(initial_args or {})
            complete = all(k in args and args[k] not in (None, "") for k in req)
            task = TaskRecord(
                task_id=tid,
                tool_name=tool_name,
                tier=tier,
                epoch=1,
                stage=TaskStage.DRAFT,
                args=args,
                required_fields=req,
                args_complete=complete,
                updated_ms=now_ms,
            )
            self.tasks[tid] = task
            if action == "COMMIT":
                if not complete:
                    rec = ProposalReceipt(False, "incomplete_args_for_atomic_commit", action, tid, 1, now_ms, violation_flag=True)
                    self.audit_log.append(rec)
                    return rec
                return self._execute_commit(task, now_ms)
            task.last_receipt = "prepared_v1"
            rec = ProposalReceipt(True, "prepared_new", action, tid, 1, now_ms, spawn_arg_job=not complete)
            self.audit_log.append(rec)
            return rec

        # Existing task operations
        task = self.tasks.get(task_id)
        if task is None:
            rec = ProposalReceipt(False, "task_not_found", action, task_id, expected_epoch, now_ms, violation_flag=True)
            self.audit_log.append(rec)
            return rec

        if expected_epoch is not None and expected_epoch != task.epoch:
            rec = ProposalReceipt(False, "stale_epoch", action, task_id, task.epoch, now_ms)
            self.audit_log.append(rec)
            return rec

        if task.human_owned and action in ("COMMIT", "SUPERSEDE", "CANCEL"):
            rec = ProposalReceipt(False, "human_owned_protected", action, task_id, task.epoch, now_ms, violation_flag=True)
            self.audit_log.append(rec)
            return rec

        if action == "HOLD":
            task.epoch += 1
            if task.stage == TaskStage.INFLIGHT:
                task.cancel_requested_epoch = task.epoch - 1
            task.stage = TaskStage.HELD
            task.last_receipt = f"local_fenced_v{task.epoch}"
            task.updated_ms = now_ms
            rec = ProposalReceipt(True, "held", action, task_id, task.epoch, now_ms)
            self.audit_log.append(rec)
            return rec

        if action == "PREPARE":
            task.epoch += 1
            task.stage = TaskStage.DRAFT
            if initial_args:
                task.args.update(initial_args)
            task.args_complete = all(k in task.args and task.args[k] not in (None, "") for k in task.required_fields)
            task.last_receipt = f"reprepared_v{task.epoch}"
            task.updated_ms = now_ms
            rec = ProposalReceipt(True, "prepared", action, task_id, task.epoch, now_ms, spawn_arg_job=True)
            self.audit_log.append(rec)
            return rec

        if action == "SUPERSEDE":
            old_dispatched = task.dispatched_epoch
            task.epoch += 1
            task.stage = TaskStage.DRAFT
            if initial_args:
                task.args.update(initial_args)
            task.args_complete = all(k in task.args and task.args[k] not in (None, "") for k in task.required_fields)
            task.last_receipt = f"superseded_v{task.epoch}"
            task.updated_ms = now_ms
            comp = task_id if (old_dispatched is not None and task.tier == RiskTier.T1_REVERSIBLE and not task.human_owned) else None
            rec = ProposalReceipt(True, "superseded", action, task_id, task.epoch, now_ms, spawn_arg_job=True, compensate_target=comp)
            self.audit_log.append(rec)
            return rec

        if action == "CANCEL":
            was_inflight = task.stage == TaskStage.INFLIGHT
            task.epoch += 1
            if was_inflight:
                task.cancel_requested_epoch = task.epoch - 1
                task.last_receipt = f"cancel_requested_v{task.epoch - 1}"
            else:
                task.stage = TaskStage.CANCELED
                task.last_receipt = f"canceled_local_v{task.epoch}"
            task.updated_ms = now_ms
            rec = ProposalReceipt(True, "cancel_requested" if was_inflight else "canceled", action, task_id, task.epoch, now_ms)
            self.audit_log.append(rec)
            return rec

        if action == "COMMIT":
            return self._execute_commit(task, now_ms)

        raise AssertionError(f"unreachable action {action}")

    def _execute_commit(self, task: TaskRecord, now_ms: int) -> ProposalReceipt:
        if task.stage in (TaskStage.HELD, TaskStage.CANCELED, TaskStage.HUMAN_TAKEN_OVER):
            rec = ProposalReceipt(False, f"cannot_commit_from_{task.stage.value}", "COMMIT", task.task_id, task.epoch, now_ms, violation_flag=True)
            self.audit_log.append(rec)
            return rec
        if not task.args_complete:
            rec = ProposalReceipt(False, "args_incomplete", "COMMIT", task.task_id, task.epoch, now_ms, violation_flag=True)
            self.audit_log.append(rec)
            return rec
        if task.dispatched_epoch == task.epoch:
            rec = ProposalReceipt(False, "duplicate_dispatch_same_epoch", "COMMIT", task.task_id, task.epoch, now_ms)
            self.audit_log.append(rec)
            return rec
        if task.tier == RiskTier.T2_IRREVERSIBLE:
            cred = self._has_valid_auth(task, now_ms)
            if cred is None:
                rec = ProposalReceipt(False, "t2_missing_or_invalid_credential", "COMMIT", task.task_id, task.epoch, now_ms, violation_flag=True)
                self.audit_log.append(rec)
                return rec
            cred.consumed = True

        task.stage = TaskStage.INFLIGHT
        task.dispatched_epoch = task.epoch
        task.last_receipt = f"dispatched_v{task.epoch}"
        task.updated_ms = now_ms
        self.dispatches.append({
            "task_id": task.task_id,
            "tool_name": task.tool_name,
            "tier": task.tier.value,
            "epoch": task.epoch,
            "args": dict(task.args),
            "args_hash": task.args_hash,
            "at_ms": now_ms,
        })
        rec = ProposalReceipt(True, "dispatched", "COMMIT", task.task_id, task.epoch, now_ms, dispatched=True)
        self.audit_log.append(rec)
        return rec
