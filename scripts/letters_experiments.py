"""Cross-person and cross-session experiments for Sanket letter classifiers.

Evaluates feature variants x models x training sets x IDLE options under:
  1) Leave-one-signer-out (LOSO): measures generalisation to strangers.
  2) Same-signer-new-session: what matters for a live demo signed by team members.

Does not import MediaPipe or OpenCV.
"""

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sanket.config import DATA_DIR, OWN_LETTERS_DIR, OWN_LETTER_CLASSES, PROJECT_ROOT
from sanket.letter_features import available_feature_variants, compute_features
from sanket.letters import build_union_labels, load_alphabet_dataset, mirror_features
from sanket.recorder import load_session

QUICK_VARIANTS: tuple[str, ...] = ("xyz63", "xy42", "bones_xyz", "rot_aligned")
QUICK_MODELS: tuple[str, ...] = ("knn", "svm", "mlp")
ALL_MODELS: tuple[str, ...] = ("knn", "svm", "mlp", "hgb")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark feature variants, models, training sets, and IDLE options."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_DIR / "alphabet_data" / "alphabet_landmarks.npz",
        help="Path to public alphabet_landmarks.npz.",
    )
    parser.add_argument(
        "--own-dir",
        type=Path,
        default=OWN_LETTERS_DIR,
        help="Directory with own-letter session .npz files (default: data/own_letters).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "reports" / "letters_experiments.csv",
        help="Output CSV path (default: reports/letters_experiments.csv).",
    )
    parser.add_argument(
        "--own-repeat",
        type=int,
        default=3,
        help="Repeat own training samples R times in dataset_plus_own (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller subset of features/models and cap public dataset for speed.",
    )
    return parser.parse_args(argv)


def _make_model(name: str, seed: int) -> Any:
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, weights="distance")
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", probability=True, random_state=seed),
        )
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            early_stopping=True,
            random_state=seed,
            max_iter=300,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Unknown model: {name!r}")


def _cap_dataset(
    X: np.ndarray,
    y: np.ndarray,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for cls_id in np.unique(y):
        idx = np.flatnonzero(y == cls_id)
        if idx.size > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        keep.extend(idx.tolist())
    keep_arr = np.sort(np.array(keep, dtype=np.int64))
    return X[keep_arr], y[keep_arr]


def _load_own_sessions_grouped(own_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(Path(own_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No session .npz files found in {own_dir}")
    sessions: list[dict[str, Any]] = []
    for path in paths:
        sess = load_session(path)
        if sess["X"].shape[0] == 0:
            continue
        sess["path"] = path
        sessions.append(sess)
    if not sessions:
        raise ValueError(f"All session files in {own_dir} are empty")
    return sessions


def _remap_session(sess: dict[str, Any], label_to_id: dict[str, int]) -> np.ndarray:
    names = [str(c) for c in sess["class_names"]]
    remap = np.array([label_to_id[n] for n in names], dtype=np.int64)
    return remap[np.asarray(sess["y"], dtype=np.int64)]


def _mirror_world(wpts: np.ndarray) -> np.ndarray:
    out = np.asarray(wpts, dtype=np.float32).copy()
    out[:, :, 0] = -out[:, :, 0]
    return out


def _transform(
    X63: np.ndarray,
    variant: str,
    world: np.ndarray | None = None,
) -> np.ndarray:
    return compute_features(X63, variant, landmarks_world=world)


def _prepare_train(
    X_own: np.ndarray,
    y_own: np.ndarray,
    w_own: np.ndarray | None,
    X_ds: np.ndarray | None,
    y_ds: np.ndarray | None,
    w_ds: np.ndarray | None,
    *,
    variant: str,
    train_set: str,
    own_repeat: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Repeat own training samples R times when combining with dataset
    if train_set == "own_only":
        X_base = X_own
        y_base = y_own
        w_base = w_own
    elif train_set == "dataset_plus_own":
        assert X_ds is not None and y_ds is not None
        X_own_rep = np.tile(X_own, (own_repeat, 1))
        y_own_rep = np.tile(y_own, own_repeat)
        X_base = np.concatenate([X_ds, X_own_rep], axis=0)
        y_base = np.concatenate([y_ds, y_own_rep], axis=0)
        if w_own is not None and w_ds is not None:
            w_own_rep = np.tile(w_own, (own_repeat, 1, 1))
            w_base = np.concatenate([w_ds, w_own_rep], axis=0)
        else:
            w_base = None
    else:
        raise ValueError(f"Unknown train_set: {train_set!r}")

    # Mirror augmentation on the TRAINING side only (mirror landmarks before feature transform).
    X_mir = mirror_features(X_base)
    w_mir = _mirror_world(w_base) if w_base is not None else None
    F_raw = _transform(X_base, variant, w_base)
    F_mir = _transform(X_mir, variant, w_mir)
    return (
        np.concatenate([F_raw, F_mir], axis=0).astype(np.float32),
        np.concatenate([y_base, y_base], axis=0).astype(np.int64),
    )


def _predict_ids(model: Any, F_test: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    probs = model.predict_proba(F_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    best_pos = np.argmax(probs, axis=1)
    preds = np.asarray(model.classes_, dtype=np.int64)[best_pos]
    return preds, elapsed_ms / max(1, len(F_test))


def _top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: dict[int, str],
    top_k: int = 10,
) -> list[tuple[str, str, int]]:
    counts: Counter[tuple[str, str]] = Counter()
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t != p:
            counts[(id_to_label[t], id_to_label[p])] += 1
    return [(a, b, int(c)) for (a, b), c in counts.most_common(top_k)]


def _filter_idle(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    idle_id: int | None,
    include_idle: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if include_idle or idle_id is None:
        return X, y, w
    mask = y != idle_id
    return X[mask], y[mask], (w[mask] if w is not None else None)


def _run_loso(
    sessions: list[dict[str, Any]],
    X_ds: np.ndarray,
    y_ds: np.ndarray,
    w_ds: np.ndarray | None,
    *,
    variant: str,
    model_name: str,
    train_set: str,
    include_idle: bool,
    idle_id: int | None,
    demo_ids: set[int],
    own_repeat: int,
    seed: int,
) -> dict[str, Any]:
    signers = sorted({s["signer"] for s in sessions})
    per_signer_acc: dict[str, float] = {}
    all_y_true: list[np.ndarray] = []
    all_y_pred: list[np.ndarray] = []
    pred_times: list[float] = []

    for held_signer in signers:
        tr_sessions = [s for s in sessions if s["signer"] != held_signer]
        te_sessions = [s for s in sessions if s["signer"] == held_signer]

        X_tr = np.concatenate([s["X"] for s in tr_sessions], axis=0)
        y_tr = np.concatenate([s["y_mapped"] for s in tr_sessions], axis=0)
        w_tr = (
            np.concatenate([s["landmarks_world"] for s in tr_sessions], axis=0)
            if variant == "world_bones_xyz"
            else None
        )
        X_te = np.concatenate([s["X"] for s in te_sessions], axis=0)
        y_te = np.concatenate([s["y_mapped"] for s in te_sessions], axis=0)
        w_te = (
            np.concatenate([s["landmarks_world"] for s in te_sessions], axis=0)
            if variant == "world_bones_xyz"
            else None
        )

        X_tr, y_tr, w_tr = _filter_idle(X_tr, y_tr, w_tr, idle_id, include_idle)
        X_te, y_te, w_te = _filter_idle(X_te, y_te, w_te, idle_id, include_idle)
        if len(y_tr) == 0 or len(y_te) == 0:
            continue

        F_tr, y_tr_aug = _prepare_train(
            X_tr, y_tr, w_tr, X_ds, y_ds, w_ds,
            variant=variant, train_set=train_set, own_repeat=own_repeat,
        )
        F_te = _transform(X_te, variant, w_te)
        clf = _make_model(model_name, seed)
        clf.fit(F_tr, y_tr_aug)
        preds, ms_per_sample = _predict_ids(clf, F_te)
        per_signer_acc[held_signer] = float((preds == y_te).mean())
        all_y_true.append(y_te)
        all_y_pred.append(preds)
        pred_times.append(ms_per_sample)

    y_true_all = np.concatenate(all_y_true) if all_y_true else np.array([], dtype=np.int64)
    y_pred_all = np.concatenate(all_y_pred) if all_y_pred else np.array([], dtype=np.int64)
    demo_mask = np.isin(y_true_all, list(demo_ids))
    demo_acc = float((y_pred_all[demo_mask] == y_true_all[demo_mask]).mean()) if demo_mask.any() else float("nan")
    mean_acc = float(np.mean(list(per_signer_acc.values()))) if per_signer_acc else float("nan")
    return {
        "per_signer_acc": per_signer_acc,
        "mean_acc": mean_acc,
        "demo_acc": demo_acc,
        "mean_ms": float(np.mean(pred_times)) if pred_times else float("nan"),
        "y_true": y_true_all,
        "y_pred": y_pred_all,
    }


def _run_same_signer_new_session(
    sessions: list[dict[str, Any]],
    X_ds: np.ndarray,
    y_ds: np.ndarray,
    w_ds: np.ndarray | None,
    *,
    variant: str,
    model_name: str,
    train_set: str,
    include_idle: bool,
    idle_id: int | None,
    own_repeat: int,
    seed: int,
) -> float | None:
    by_signer: dict[str, list[dict[str, Any]]] = {}
    for s in sessions:
        by_signer.setdefault(s["signer"], []).append(s)

    scores: list[float] = []
    for signer, s_list in sorted(by_signer.items()):
        if len(s_list) < 2:
            continue
        for held_idx, te_sess in enumerate(s_list):
            tr_sessions = [
                s for s in sessions if s["path"] != te_sess["path"]
            ]
            X_tr = np.concatenate([s["X"] for s in tr_sessions], axis=0)
            y_tr = np.concatenate([s["y_mapped"] for s in tr_sessions], axis=0)
            w_tr = (
                np.concatenate([s["landmarks_world"] for s in tr_sessions], axis=0)
                if variant == "world_bones_xyz"
                else None
            )
            X_te, y_te = te_sess["X"], te_sess["y_mapped"]
            w_te = te_sess["landmarks_world"] if variant == "world_bones_xyz" else None

            X_tr, y_tr, w_tr = _filter_idle(X_tr, y_tr, w_tr, idle_id, include_idle)
            X_te, y_te, w_te = _filter_idle(X_te, y_te, w_te, idle_id, include_idle)
            if len(y_tr) == 0 or len(y_te) == 0:
                continue

            F_tr, y_tr_aug = _prepare_train(
                X_tr, y_tr, w_tr, X_ds, y_ds, w_ds,
                variant=variant, train_set=train_set, own_repeat=own_repeat,
            )
            F_te = _transform(X_te, variant, w_te)
            clf = _make_model(model_name, seed)
            clf.fit(F_tr, y_tr_aug)
            preds, _ms = _predict_ids(clf, F_te)
            scores.append(float((preds == y_te).mean()))

    return float(np.mean(scores)) if scores else None


def main(argv: list[str] | None = None) -> int:
    """Run the cross-person / cross-session experiment grid."""
    args = parse_args(argv)
    sessions = _load_own_sessions_grouped(args.own_dir)
    ds_meta = load_alphabet_dataset(args.dataset)
    raw_ds_path = args.dataset.with_name("alphabet_landmarks_raw.npz")

    label_to_id = build_union_labels(
        ds_meta["class_names"],
        *[s["class_names"] for s in sessions],
    )
    id_to_label = {v: k for k, v in label_to_id.items()}
    idle_id = label_to_id.get("IDLE")
    demo_ids = {label_to_id[c] for c in OWN_LETTER_CLASSES if c in label_to_id}

    ds = load_alphabet_dataset(args.dataset, label_to_id=label_to_id)
    X_ds, y_ds = ds["X"], ds["y"]
    w_ds: np.ndarray | None = None
    has_ds_world = False
    if raw_ds_path.exists():
        with np.load(raw_ds_path, allow_pickle=False) as z:
            if "landmarks_world" in z.files:
                w_ds = np.asarray(z["landmarks_world"], dtype=np.float32)
                has_ds_world = True

    if args.quick:
        X_ds, y_ds = _cap_dataset(X_ds, y_ds, max_per_class=20, seed=args.seed)
        w_ds = None
        has_ds_world = False

    for s in sessions:
        s["y_mapped"] = _remap_session(s, label_to_id)

    signers = sorted({s["signer"] for s in sessions})
    has_own_world = all(s["landmarks_world"] is not None for s in sessions)
    multi_session_signers = [
        sg for sg in signers if sum(1 for s in sessions if s["signer"] == sg) >= 2
    ]

    print(f"Own sessions: {len(sessions)} | signers: {signers}")
    print(
        "Protocols:\n"
        "  (1) Leave-one-signer-out (LOSO): measures GENERALISATION TO STRANGERS.\n"
        "  (2) Same-signer-new-session: what MATTERS FOR A LIVE DEMO signed by team members."
    )
    if len(signers) < 3:
        print(
            f"WARNING: Only {len(signers)} signer(s) available (< 3). "
            "Leave-one-signer-out results are WEAK EVIDENCE!"
        )
    if not multi_session_signers:
        print(
            "NOTE: No signer has 2+ sessions yet, so protocol (2) "
            "same-signer-new-session cannot run until a signer records a second session."
        )

    variants = list(QUICK_VARIANTS) if args.quick else available_feature_variants(has_own_world)
    models = list(QUICK_MODELS) if args.quick else list(ALL_MODELS)
    train_sets = ("own_only", "dataset_plus_own")
    idle_opts = (True, False)

    rows: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    best_score = -1.0

    for variant in variants:
        if variant == "world_bones_xyz" and not has_own_world:
            continue
        for train_set in train_sets:
            if variant == "world_bones_xyz" and train_set == "dataset_plus_own" and not has_ds_world:
                continue
            for model_name in models:
                for include_idle in idle_opts:
                    loso = _run_loso(
                        sessions,
                        X_ds,
                        y_ds,
                        w_ds,
                        variant=variant,
                        model_name=model_name,
                        train_set=train_set,
                        include_idle=include_idle,
                        idle_id=idle_id,
                        demo_ids=demo_ids,
                        own_repeat=args.own_repeat,
                        seed=args.seed,
                    )
                    same_sess = None
                    if multi_session_signers:
                        same_sess = _run_same_signer_new_session(
                            sessions,
                            X_ds,
                            y_ds,
                            w_ds,
                            variant=variant,
                            model_name=model_name,
                            train_set=train_set,
                            include_idle=include_idle,
                            idle_id=idle_id,
                            own_repeat=args.own_repeat,
                            seed=args.seed,
                        )
                    row: dict[str, Any] = {
                        "feature": variant,
                        "model": model_name,
                        "train_set": train_set,
                        "idle_opt": "with_idle" if include_idle else "no_idle",
                        "loso_mean_acc": round(loso["mean_acc"], 4),
                        "loso_demo_acc": round(loso["demo_acc"], 4),
                        "same_signer_new_sess": (
                            round(same_sess, 4) if same_sess is not None else None
                        ),
                        "ms_per_sample": round(loso["mean_ms"], 4),
                    }
                    for sg, acc in sorted(loso["per_signer_acc"].items()):
                        row[f"loso_{sg}"] = round(acc, 4)
                    rows.append(row)
                    print(
                        f"  [{len(rows):3d}] {variant:<15} {model_name:<4} "
                        f"{train_set:<16} {row['idle_opt']:<9} "
                        f"loso_mean={row['loso_mean_acc']:.4f} "
                        f"demo={row['loso_demo_acc']:.4f}",
                        flush=True,
                    )

                    if loso["mean_acc"] > best_score:
                        best_score = loso["mean_acc"]
                        best_payload = {
                            "row": row,
                            "y_true": loso["y_true"],
                            "y_pred": loso["y_pred"],
                        }

    results_df = pd.DataFrame(rows).sort_values("loso_mean_acc", ascending=False).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.out, index=False)

    print("\n=== Experiment Table (sorted by loso_mean_acc) ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved full table -> {args.out}")

    if best_payload is not None:
        r = best_payload["row"]
        print(
            f"\n=== Best config: {r['feature']} | {r['model']} | {r['train_set']} | {r['idle_opt']} "
            f"(loso_mean_acc={r['loso_mean_acc']:.4f}, ms/sample={r['ms_per_sample']:.4f}) ==="
        )
        yt = best_payload["y_true"]
        yp = best_payload["y_pred"]
        present = sorted(set(yt.tolist()) | set(yp.tolist()))
        present_names = [id_to_label[i] for i in present]
        print(
            classification_report(
                yt, yp, labels=present, target_names=present_names, zero_division=0
            )
        )
        print("Top 10 confusions (true -> predicted):")
        confs = _top_confusions(yt, yp, id_to_label, top_k=10)
        if confs:
            for src, dst, cnt in confs:
                print(f"  {src} -> {dst}: {cnt}")
        else:
            print("  (none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
