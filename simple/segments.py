"""Which segments of a training record run training updates, and where a fork's own segments start.

Segment k replays chain entry k to entry k + 1. It trains only when its end entry has a later
control.global_step than its start. One whose step stays the same (a phase or epoch transition,
or a fork entry) runs no update: it only replaces the optimizer or records a control change, and
replays in about a second. A step that goes down never happens in an honest record, so that
segment is put with the ones replayed on every check rather than left to chance.

A segment is unclassified when its start or end entry has no integer control.global_step
(missing, a boolean, a float, a string, ...). Training always writes one, so such a boundary is
malformed. It must not be drawn as a training segment, where it could take the only draw, and
leaving it out of random checks would hide it from them, so a random check refuses a range that
holds one. A segment chosen by number still replays and is reported as unclassified.

A random check spends its picks on segments that train and replays the others as well, so a
change at a transition is still caught by every check.

A fork's run publishes checkpoints only from its fork point on (#451, #515). `ovl.py fork` forks
only from a boundary that is not already forked, so a record has at most one fork entry; a record
with more is refused rather than guessed at.

`ovl.py verify` and `verify_segment.sh` both use this module, so the two cannot pick
differently. It needs only the standard library."""
import secrets


def _step(entry):
    """The entry's control.global_step if it is an integer (a bool is not one), else None."""
    control = entry.get("control") if isinstance(entry, dict) else None
    value = control.get("global_step") if isinstance(control, dict) else None
    return value if type(value) is int else None


def updates(chain, k):
    """True if segment k trains, False if it runs no update, None if it is unclassified."""
    a, b = _step(chain[k]), _step(chain[k + 1])
    return None if a is None or b is None else b > a


def update_segments(chain, start=0):
    """Return (training, still, unclassified): the segments from `start` on that run updates,
    those that don't, and those whose step counts can't be read."""
    groups = {True: [], False: [], None: []}
    for k in range(start, len(chain) - 1):
        groups[updates(chain, k)].append(k)
    return groups[True], groups[False], groups[None]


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
    """The segments a random check replays, sorted: up to `count` picks from the segments that
    train, every segment without an update, and `chosen`; picks and the segments without an update
    start at first_own_segment. Raises ValueError if that range holds an unclassified segment."""
    start = first_own_segment(chain)
    training, still, unclassified = update_segments(chain, start)
    if unclassified:
        k = unclassified[0]
        bad = next(i for i in (k, k + 1) if _step(chain[i]) is None)
        more = f" (and {len(unclassified) - 1} more)" if len(unclassified) > 1 else ""
        raise ValueError(f"segment {k}{more} is unclassified: entry {bad} has no integer control.global_step, "
                         "so a random check can't tell whether it trains; choose segments by number instead")
    chosen = sorted(set(chosen))
    pool = [k for k in training if k not in chosen]
    picks = [pool.pop(secrets.randbelow(len(pool))) for _ in range(min(count, len(pool)))]
    return sorted(set(chosen) | set(picks) | set(still))
