"""Which segments of a training record run training updates.

Segment k replays chain entry k to entry k + 1. A segment whose end entry has the same
control.global_step as its start (a phase or epoch transition, or a fork entry) runs no update:
it only replaces the optimizer or records a control change, and replays in about a second. A
random check spends its pick on a segment that trains and replays the others as well, so a
change at a transition is still caught by every check. A segment whose step counts can't be
read counts as one that trains, so a record without them is checked as before.

A fork's run publishes checkpoints only from its fork point on, so random checks of a fork stay
at or after the segment that ends at its fork entry (#515).

`ovl.py verify --random` and `verify_segment.sh` both use this module, so the two cannot
pick differently. It needs only the standard library."""
import secrets


def _step(entry):
    control = entry.get("control") if isinstance(entry, dict) else None
    value = control.get("global_step") if isinstance(control, dict) else None
    return value if type(value) is int else None


def update_segments(chain):
    """Return (training, still): the segments that run updates, and those that don't."""
    training, still = [], []
    for k in range(len(chain) - 1):
        a, b = _step(chain[k]), _step(chain[k + 1])
        (still if a is not None and a == b else training).append(k)
    return training, still


def first_random_segment(chain):
    """The first segment a random check may pick: the one ending at the last fork entry, else 0."""
    return max([0] + [i - 1 for i, e in enumerate(chain) if isinstance(e, dict) and e.get("kind") == "fork"])


def random_segments(chain, count, chosen=()):
    """The segments a random check replays, sorted: `count` picks from the segments that train
    (fewer if not enough are left), every segment without an update, and `chosen`; the picks and
    the segments without an update start at first_random_segment."""
    start = first_random_segment(chain)
    training, still = ([k for k in group if k >= start] for group in update_segments(chain))
    chosen = sorted(set(chosen))
    pool = [k for k in training if k not in chosen]
    picks = [pool.pop(secrets.randbelow(len(pool))) for _ in range(min(count, len(pool)))]
    return sorted(set(chosen) | set(picks) | set(still))
