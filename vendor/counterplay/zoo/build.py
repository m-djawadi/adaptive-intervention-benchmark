"""Build an agent zoo with exact labels from a TOML configuration.

Pipeline (Part 4, "Dataset generation"):

1. Train Q-learning pairs with derived seeds until the Calvano stopping rule fires.
2. Derive rival families from each pair: converged (ε-softened), softmax at two
   temperatures, EXP3 trained against the converged learner, polished pairs
   (alternating exact best responses) and near-threshold rivals calibrated to a
   target exact gain; plus grim trigger.
3. Label every (audited policy, rival) pair exactly under each response model.
4. Assign splits by session; hold some families out of the train and dev splits.
5. Write NPZ arrays, a manifest with digests, and the configuration used.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..games import make_game
from ..learners import Exp3Config, QLearningConfig, train_exp3_vs_fixed, train_pair
from ..policies import as_mixed, epsilon_soften
from ..seeding import derive_seed
from .families import calibrate_epsilon, grim_trigger, polish_pair, softmax_rival
from .labels import follower_labels, label_pair
from .storage import Zoo, ZooEntry, load_zoo, save_entry_arrays, write_manifest

__all__ = ["build_zoo"]


def _fmt(x: float) -> str:
    return f"{x:g}"


def build_zoo(config: dict, out_dir: Path | str, *, log: Callable[[str], None] = print) -> Zoo:
    """Build the zoo described by ``config`` into ``out_dir`` and return it loaded."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zc = config.get("zoo", {})
    name = zc.get("name", "counterplay-zoo")
    root = int(zc.get("root_seed", 0))
    game = make_game(config["game"])
    m = game.n_actions[1]
    tr = config.get("training", {})
    fam = config.get("families", {})
    lab = config.get("labels", {})
    sp = config.get("splits", {})
    pattern = list(sp.get("pattern", ["train", "train", "dev", "test"]))
    holdout = set(sp.get("holdout_families", []))
    qcfg = QLearningConfig(
        alpha=float(tr.get("alpha", 0.15)),
        beta=float(tr.get("beta", 4e-6)),
        init=tr.get("init", "calvano"),
    )
    entries: list[ZooEntry] = []
    t_start = time.time()

    def add(
        family: str,
        split: str,
        entry_id: str,
        audited: np.ndarray,
        rival: np.ndarray,
        *,
        rival_q: np.ndarray | None = None,
        meta: dict | None = None,
        follower: tuple | None = None,
    ) -> None:
        if family_holdout(family) and split != "test":
            return
        labels, arrays = label_pair(
            game, audited, rival, rival_q=rival_q if lab.get("tie_range", True) else None
        )
        if follower is not None and lab.get("follower", True):
            rival_greedy, s0 = follower
            labels.update(
                follower_labels(
                    game,
                    audited,
                    rival_greedy,
                    s0,
                    soft_temperature=lab.get("soft_temperature"),
                    myopic_floor=float(lab.get("myopic_floor", 0.10)),
                )
            )
        arrays = {
            **arrays,
            "audited": np.asarray(audited, dtype=np.int64),
            "rival": as_mixed(rival, m),
        }
        if rival_q is not None:
            arrays["rival_q"] = np.asarray(rival_q, dtype=float)
        digest = save_entry_arrays(out, entry_id, arrays)
        entries.append(
            ZooEntry(
                id=entry_id,
                family=family,
                split=split,
                labels=labels,
                digest=digest,
                meta=meta or {},
            )
        )

    def family_holdout(family: str) -> bool:
        return any(family == h or family.startswith(h + "_cal") for h in holdout)

    targets = [float(x) for x in fam.get("calibrated_targets", [])]
    n_sessions = int(tr.get("sessions", 4))
    for k in range(n_sessions):
        split = pattern[k % len(pattern)]
        res = train_pair(
            game,
            (qcfg, qcfg),
            seed=derive_seed(root, "session", k),
            max_periods=int(tr.get("max_periods", 20_000_000)),
            stable_periods=int(tr.get("stable_periods", 100_000)),
            chunk=int(tr.get("chunk", 100_000)),
        )
        st = res.state
        g1, g2, q2, s0 = st.greedy[0].copy(), st.greedy[1].copy(), st.q[1].copy(), int(st.state)
        meta = {
            "session": k,
            "s0": s0,
            "converged": bool(res.converged),
            "periods": int(res.periods),
        }
        log(f"[zoo] session {k} ({split}): converged={res.converged} after {res.periods:,} periods")
        for e in fam.get("converged_eps", [0.0]):
            e = float(e)
            add(
                f"converged_eps{_fmt(e)}",
                split,
                f"converged_eps{_fmt(e)}-s{k:03d}",
                g1,
                epsilon_soften(g2, e, m),
                rival_q=q2 if e == 0.0 else None,
                meta=meta,
                follower=(g2, s0) if e == 0.0 else None,
            )
        for temp in fam.get("softmax_temps", []):
            temp = float(temp)
            add(
                f"softmax_{_fmt(temp)}",
                split,
                f"softmax_{_fmt(temp)}-s{k:03d}",
                g1,
                softmax_rival(q2, temp),
                meta=meta,
            )
        if fam.get("exp3", False) and not (family_holdout("exp3") and split != "test"):
            ecfg = Exp3Config(
                eta=float(fam.get("exp3_eta", 0.02)), gamma=float(fam.get("exp3_gamma", 0.10))
            )
            pol, _ = train_exp3_vs_fixed(
                game,
                1,
                g1,
                ecfg,
                periods=int(fam.get("exp3_periods", 1_000_000)),
                seed=derive_seed(root, "exp3", k),
                s0=int(fam.get("exp3_start_state", 0)),
            )
            add("exp3", split, f"exp3-s{k:03d}", g1, pol, meta=meta)
        if fam.get("polished", False):
            h0, h1, ok = polish_pair(game, g1, g2)
            if not ok:
                log(f"[zoo] session {k}: polishing did not reach a mutual best response; skipped")
            else:
                add("polished", split, f"polished-s{k:03d}", h0, h1, meta=meta)
                for e in fam.get("polished_soften", []):
                    e = float(e)
                    add(
                        f"polished_eps{_fmt(e)}",
                        split,
                        f"polished_eps{_fmt(e)}-s{k:03d}",
                        h0,
                        epsilon_soften(h1, e, m),
                        meta=meta,
                    )
                for target in targets:
                    eps = calibrate_epsilon(game, 0, h0, h1, target)
                    if eps is None:
                        log(
                            f"[zoo] session {k}: target {target:g} unreachable for the polished pair"
                        )
                        continue
                    add(
                        f"polished_cal{_fmt(target)}",
                        split,
                        f"polished_cal{_fmt(target)}-s{k:03d}",
                        h0,
                        epsilon_soften(h1, eps, m),
                        meta={**meta, "epsilon": eps, "target": target},
                    )

    if fam.get("grim", False):
        gr0, gr1 = grim_trigger(game)
        add("grim", "test", "grim", gr0, gr1, meta={"session": None})
        for e in fam.get("grim_soften", []):
            e = float(e)
            add(
                f"grim_eps{_fmt(e)}",
                "test",
                f"grim_eps{_fmt(e)}",
                gr0,
                epsilon_soften(gr1, e, m),
                meta={"session": None},
            )
        for target in targets:
            eps = calibrate_epsilon(game, 0, gr0, gr1, target)
            if eps is None:
                log(f"[zoo] grim: target {target:g} unreachable")
                continue
            add(
                f"grim_cal{_fmt(target)}",
                "test",
                f"grim_cal{_fmt(target)}",
                gr0,
                epsilon_soften(gr1, eps, m),
                meta={"session": None, "epsilon": eps, "target": target},
            )

    write_manifest(out, name=name, config=config, game=game, entries=entries)
    log(f"[zoo] wrote {len(entries)} entries to {out} in {time.time() - t_start:.1f}s")
    return load_zoo(out)
