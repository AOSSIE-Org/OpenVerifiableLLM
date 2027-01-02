"""Which segments of a training record run training updates.

Segment k replays chain entry k to entry k + 1. It trains only when its end entry has a later
control.global_step than its start. One whose step stays the same (a phase or epoch transition,
or a fork entry) runs no update: it only replaces the optimizer or records a control change, and
replays in about a second. A step that goes down never happens in an honest record, so that
segment is put with the ones replayed on every check rather than left to chance. A random check
spends its picks on segments that train and replays the others as well, so a change at a
transition is still caught by every check. A segment whose step counts can't be read counts as
one that trains, so a record without them is checked as before.

A fork's run publishes checkpoints only from its fork point on (#451, #515), so random checks of
a fork stay at or after the segment that ends at its fork entry. `ovl.py fork` forks only from a
boundary that is not already forked, so a record has at most one fork entry; a record with more
is refused rather than guessed at.

`ovl.py verify` and `verify_segment.sh` both use this module, so the two cannot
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
        (training if a is None or b is None or b > a else still).append(k)
    return training, still


def first_own_segment(chain):
    """0, or K for a fork made at boundary K: it has entries 0..K of its source run but only the
    checkpoints from K on, so it can replay segments K and later. Raises ValueError for a record
    with more than one fork entry, which `ovl.py fork` cannot make."""
    forks = [i for i, e in enumerate(chain) if i and isinstance(e, dict) and e.get("kind") == "fork"]
    if len(forks) > 1:
        raise ValueError(f"the chain has {len(forks)} fork entries ({', '.join(map(str, forks))}); a fork is made "
                         "only from a boundary that is not already forked, so a record has at most one")
    return forks[0] - 1 if forks else 0


def random_segments(chain, count, chosen=()):
    """The segments a random check replays, sorted: `count` picks from the segments that train
    (fewer if not enough are left), every segment without an update, and `chosen`; the picks and
    the segments without an update start at first_own_segment."""
    start = first_own_segment(chain)
    training, still = ([k for k in group if k >= start] for group in update_segments(chain))
    chosen = sorted(set(chosen))
    pool = [k for k in training if k not in chosen]
    picks = [pool.pop(secrets.randbelow(len(pool))) for _ in range(min(count, len(pool)))]
    return sorted(set(chosen) | set(picks) | set(still))
