"""Bounded, verifier-gated self-training (bst).

The model proposes solutions. An external controller verifies them in an
isolated sandbox, trains a candidate adapter, evaluates it against the
incumbent, and decides whether to promote or roll back. Model output is
treated as untrusted data throughout; it never touches the controller's
tasks, verifier, registry, or promotion logic.
"""

__version__ = "0.1.0"
