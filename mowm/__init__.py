# mowm/__init__.py
"""MoWM — General-Purpose Mixture of World Models.

Self-organizing recursive expert worlds with a living axiom library,
14 domain modules, discovery loop via symbolic regression, and
dynamic expert spawn/prune.

Public API (v0.3.0):
    MoWMPipeline — End-to-end pipeline orchestrator
    AxiomLibrary — Global world axiom storage
    Axiom — Single axiom dataclass
    World — Recursive expert world model
    MoWMRouter — Dynamic expert routing
    DiscoveryLoop — Symbolic regression discovery
    SafeFormulaExecutor — Safe formula evaluation executor
    CausalGraph — VSA-backed causal graph
    LogicEngine — Dual-mode deductive/probabilistic logic
    SequenceEncoder — DNA / temporal / token sequence encoder
    PhasorEngine — Harmonic phasor bank for frequency-domain encoding
    IdentityState — Personal world model with Plutchik emotions
    GridWorld — 2-D simulation environment
    MoWMTrainer — Training loop with prediction + confidence loss
    QAPipeline — Q&A orchestrator (direct-first, augmented-fallback)
    QAResponse — Structured Q&A answer dataclass
"""

__version__ = "0.3.0"

# The public names load on first use (PEP 562), so a light submodule such as ``mowm.laws`` can be
# imported without the GPU stack (cubemind, grilly) starting (CubbyLLM order 0145).
_LAZY = {
    "Axiom": "mowm.axiom_library",
    "AxiomLibrary": "mowm.axiom_library",
    "CausalGraph": "mowm.causal_graph",
    "DiscoveryLoop": "mowm.discovery",
    "SafeFormulaExecutor": "mowm.executor",
    "IdentityState": "mowm.identity_state",
    "LogicEngine": "mowm.logic_engine",
    "PhasorEngine": "mowm.phasor_engine",
    "MoWMPipeline": "mowm.pipeline",
    "StepResult": "mowm.pipeline",
    "QAPipeline": "mowm.qa",
    "QAResponse": "mowm.qa",
    "MoWMRouter": "mowm.router",
    "SequenceEncoder": "mowm.sequence_encoder",
    "GridWorld": "mowm.sim_environment",
    "MoWMTrainer": "mowm.training",
    "World": "mowm.world",
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'mowm' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "Axiom",
    "AxiomLibrary",
    "CausalGraph",
    "DiscoveryLoop",
    "GridWorld",
    "IdentityState",
    "LogicEngine",
    "MoWMPipeline",
    "MoWMRouter",
    "MoWMTrainer",
    "PhasorEngine",
    "QAPipeline",
    "QAResponse",
    "SafeFormulaExecutor",
    "SequenceEncoder",
    "StepResult",
    "World",
]
