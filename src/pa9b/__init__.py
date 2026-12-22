"""PA-9B v4.2: Bilingual 80ms Full-Duplex Voice Action Model & Streaming KV-Cache Infra."""

__version__ = "0.4.2"

from pa9b.schema import (
    ACTION_TO_ID,
    ACTIONS,
    ID_TO_ACTION,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
)

__all__ = [
    "__version__",
    "ACTIONS",
    "ACTION_TO_ID",
    "ID_TO_ACTION",
    "AuthCredential",
    "RiskTier",
    "TaskRecord",
    "TaskStage",
    "TransactionArbiter",
    "TaskTableEncoder",
    "ZeroInitStateAdapter",
    "CausalAudioWindow",
    "TransactionControlHead",
    "CausalWindowKVCache",
    "SinkWindowKVManager",
    "CoWBranchState",
    "HybridForkManager",
    "format_task_prefix",
    "format_task_delta_event",
    "causal_dual_row_verify",
]

_TORCH_EXPORTS = {
    "TaskTableEncoder": "pa9b.heads",
    "ZeroInitStateAdapter": "pa9b.heads",
    "CausalAudioWindow": "pa9b.heads",
    "TransactionControlHead": "pa9b.heads",
    "CausalWindowKVCache": "pa9b.streaming_kv",
    "SinkWindowKVManager": "pa9b.streaming_kv",
    "CoWBranchState": "pa9b.streaming_kv",
    "HybridForkManager": "pa9b.streaming_kv",
    "format_task_prefix": "pa9b.streaming_kv",
    "format_task_delta_event": "pa9b.streaming_kv",
    "causal_dual_row_verify": "pa9b.streaming_kv",
}


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        import importlib

        mod = importlib.import_module(_TORCH_EXPORTS[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'pa9b' has no attribute {name!r}")
