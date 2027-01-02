"""Which segments of a training record run training updates, where a fork's own segments start,
and what a random check replays.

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

A random check draws its picks from the segments that train and replays every segment without
an update as well. The draws and those extra boundary checks are kept apart, so a report can say
how many training updates were replayed: a request for one draw names the one segment drawn,
and a fork with only a transition left says that no training update was replayed.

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


def random_selection(chain, count, chosen=()):
    """What a random check replays, as {"requested", "drawn", "no_update", "chosen"}: up to
    `count` draws from the segments that train, every segment without an update, and the
    segments `chosen` by number; draws and the segments without an update start at
    first_own_segment. A chosen segment is not drawn again, and one without an update is listed
    once, under chosen. Raises ValueError if that range holds an unclassified segment."""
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
    drawn = sorted(pool.pop(secrets.randbelow(len(pool))) for _ in range(min(count, len(pool))))
    return {"requested": count, "drawn": drawn, "no_update": [k for k in still if k not in chosen], "chosen": chosen}


def check_selection(chain, selection, replayed):
    """Check a selection that random_selection made for this chain, and that `replayed` are its
    segments; return it with sorted lists. Raises ValueError if it doesn't follow the rule."""
    keys = ("chosen", "drawn", "no_update", "requested")
    if not isinstance(selection, dict) or sorted(selection) != list(keys):
        raise ValueError(f"a selection has exactly the keys {', '.join(keys)}")
    lists = [selection[k] for k in ("drawn", "no_update", "chosen")]
    requested = selection["requested"]
    if type(requested) is not int or requested < 0 or any(
            not isinstance(group, list) or any(type(k) is not int for k in group) for group in lists):
        raise ValueError("requested must be a count, and drawn, no_update and chosen lists of segment numbers")
    drawn, no_update, chosen = (sorted(set(group)) for group in lists)
    start = first_own_segment(chain)
    training, still, unclassified = update_segments(chain, start)
    if unclassified:
        raise ValueError(f"segment {unclassified[0]} is unclassified, so the chain allows no random pick")
    left = [k for k in training if k not in chosen]
    if not set(drawn) <= set(left) or len(drawn) != min(requested, len(left)) \
            or no_update != [k for k in still if k not in chosen]:
        raise ValueError("it is not a random pick that this chain allows")
    if sorted(set(drawn) | set(no_update) | set(chosen)) != sorted(set(replayed)):
        raise ValueError("its segments differ from --segment")
    return {"requested": requested, "drawn": drawn, "no_update": no_update, "chosen": chosen}


def random_segments(chain, count, chosen=()):
    """The segments a random check replays, sorted (see random_selection)."""
    s = random_selection(chain, count, chosen)
    return sorted(set(s["drawn"]) | set(s["no_update"]) | set(s["chosen"]))


def draw_lines(selection):
    """Lines that keep the draws apart from the boundary checks a random check adds."""
    drawn, requested = selection["drawn"], selection["requested"]
    if drawn:
        line = (f"random draws: {len(drawn)} of {requested} requested, from the segments that train: "
                f"segment{'s' if len(drawn) > 1 else ''} {', '.join(map(str, drawn))}")
    else:
        line = f"random draws: 0 of {requested} requested: no segment that trains is left to draw"
    lines = [line]
    if selection["no_update"]:
        lines.append("no-update segments replayed on every random check, not counted as draws: "
                     + ", ".join(map(str, selection["no_update"])))
    return lines
