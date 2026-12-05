"""Failure categories used by the pilot's bounded recovery paths."""


class RetryableBackendError(RuntimeError):
    """No authoritative answer, or a failed command; retry within a durable budget."""


class PermanentBackendError(RuntimeError):
    """The execution contract is broken; do not recreate/adopt resources."""


class ResourceLostError(PermanentBackendError):
    """An authoritative read confirms loss of the previously recorded Job UID."""


class ConflictError(PermanentBackendError):
    """HTTP 409 Conflict: a write precondition no longer matched the object."""


class EvidenceInvalid(ValueError):
    """Published evidence is absent, corrupted, or inconsistent."""


class EvidenceUnavailable(OSError):
    """Evidence could not be read; retry only within the persisted budget."""


class WriterStillActive(RuntimeError):
    """trainer.lock is held although the platform reports no active attempt.

    Deliberately NOT a BlockingIOError: this is a live writer (for example a
    force-deleted Pod whose container keeps running), not contention on the
    controller lock. Wait within the persisted budget, then fail durably.
    """
