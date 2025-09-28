import os
import argparse
import random
import csv
import time
from collections import defaultdict
from typing import List, Tuple, Dict

import numpy as np

# Local imports
from signature_matcher import SignatureVerifier


def _fallback_path(path: str) -> str:
    base, ext = os.path.splitext(path)
    ts = time.strftime("%Y%m%d_%H%M%S")
    return f"{base}_{ts}{ext}"


def list_images(dir_path: str) -> List[str]:
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    files = [os.path.join(dir_path, f) for f in os.listdir(dir_path)
             if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))]
    files.sort()
    if not files:
        raise FileNotFoundError(f"No images found in {dir_path}")
    return files

# --- Dataset helpers: BHSig260-Hindi ---

def bhsig_subject_id_from_filename(path: str) -> str:
    # Example: H-S-1-G-01.tif -> subject id 'H-S-1'
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split('-')
    if len(parts) >= 3:
        return '-'.join(parts[:3])
    return stem


def list_images_bhsig(root_dir: str, subsets: list[str]) -> list[str]:
    files: list[str] = []
    for sub in subsets:
        d = os.path.join(root_dir, sub)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                files.append(os.path.join(d, f))
    files.sort()
    return files


def split_genuine_forged_bhsig(paths: list[str]) -> tuple[list[str], list[str]]:
    genu = [p for p in paths if "-G-" in os.path.basename(p)]
    forg = [p for p in paths if "-F-" in os.path.basename(p)]
    return genu, forg


def build_subject_map_bhsig(paths: list[str]) -> Dict[str, List[str]]:
    m: Dict[str, List[str]] = defaultdict(list)
    for p in paths:
        sid = bhsig_subject_id_from_filename(p)
        m[sid].append(p)
    return m



def subject_id_from_filename(path: str) -> str:
    """
    Extract subject id from filename by taking the last 3 digits of the stem.
    Works with filenames like 00100001.png, 02101001.png, etc.
    Keeps leading zeros (as string).
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    # Take last 3 numeric characters
    digits = ''.join([c for c in stem if c.isdigit()])
    if len(digits) < 3:
        return stem
    return digits[-3:]


def build_subject_map(paths: List[str]) -> Dict[str, List[str]]:
    m: Dict[str, List[str]] = defaultdict(list)
    for p in paths:
        sid = subject_id_from_filename(p)
        m[sid].append(p)
    return m


def sample_genuine_pairs(gen_map: Dict[str, List[str]], num_pairs: int, seed: int) -> List[Tuple[str, str, int]]:
    """Return list of (p1, p2, match=1) for same-subject, different images."""
    rng = random.Random(seed)
    candidates = []
    for sid, imgs in gen_map.items():
        if len(imgs) >= 2:
            # Add all combinations as candidates
            # To keep fast, sample 1 random pair per subject first
            i1, i2 = rng.sample(imgs, 2)
            candidates.append((i1, i2, 1))
    # If need more pairs than subjects provide, extend with additional random pairs from subjects with >=2
    if num_pairs is None or num_pairs <= 0:
        return candidates
    if len(candidates) >= num_pairs:
        return rng.sample(candidates, num_pairs)

    remaining = num_pairs - len(candidates)
    # Prepare a pool of subjects with >=2 genuine images
    pool = [sid for sid, imgs in gen_map.items() if len(imgs) >= 2]
    while remaining > 0 and pool:
        sid = rng.choice(pool)
        imgs = gen_map[sid]
        i1, i2 = rng.sample(imgs, 2)
        candidates.append((i1, i2, 1))
        remaining -= 1
    return candidates


def sample_forged_pairs(gen_map: Dict[str, List[str]], forg_map: Dict[str, List[str]], num_pairs: int, seed: int) -> List[Tuple[str, str, int]]:
    """Return list of (genuine_img, forged_img, match=0) for same subject id present in both maps."""
    rng = random.Random(seed)
    common = [sid for sid in gen_map.keys() if sid in forg_map]
    if not common:
        return []

    pairs = []
    if num_pairs is None or num_pairs <= 0:
        # One pair per subject by default
        for sid in common:
            g = rng.choice(gen_map[sid])
            f = rng.choice(forg_map[sid])
            pairs.append((g, f, 0))
        return pairs

    # Randomly sample subjects, possibly with replacement if needed
    for _ in range(num_pairs):
        sid = rng.choice(common)
        g = rng.choice(gen_map[sid])
        f = rng.choice(forg_map[sid])
        pairs.append((g, f, 0))
    return pairs



def genuine_pairs_by_mode(gen_map: Dict[str, List[str]], mode: str, num_pairs: int, seed: int) -> List[Tuple[str, str, int]]:
    rng = random.Random(seed)
    if mode == "all":
        pairs: List[Tuple[str, str, int]] = []
        for sid, imgs in gen_map.items():
            n = len(imgs)
            if n < 2:
                continue
            for i in range(n):
                for j in range(i + 1, n):
                    pairs.append((imgs[i], imgs[j], 1))
        return pairs
    elif mode == "per_subject":
        # One random pair per subject (if possible)
        out: List[Tuple[str, str, int]] = []
        for sid, imgs in gen_map.items():
            if len(imgs) >= 2:
                i1, i2 = rng.sample(imgs, 2)
                out.append((i1, i2, 1))
        return out
    elif mode == "random_n":
        # Use the existing sampler logic which spreads across subjects
        return sample_genuine_pairs(gen_map, num_pairs=num_pairs, seed=seed)
    else:
        raise ValueError(f"Unknown genuine pairing mode: {mode}")


def forged_pairs_by_mode(gen_map: Dict[str, List[str]], forg_map: Dict[str, List[str]], mode: str, num_pairs: int, seed: int) -> List[Tuple[str, str, int]]:
    rng = random.Random(seed)
    common = [sid for sid in gen_map.keys() if sid in forg_map]
    if not common:
        return []

    if mode == "all":
        pairs: List[Tuple[str, str, int]] = []
        for sid in common:
            for g in gen_map[sid]:
                for f in forg_map[sid]:
                    pairs.append((g, f, 0))
        return pairs
    elif mode == "per_subject":
        # One random pair per subject
        out: List[Tuple[str, str, int]] = []
        for sid in common:
            g = rng.choice(gen_map[sid])
            f = rng.choice(forg_map[sid])
            out.append((g, f, 0))
        return out
    elif mode == "random_n":
        return sample_forged_pairs(gen_map, forg_map, num_pairs=num_pairs, seed=seed)
    else:
        raise ValueError(f"Unknown forged pairing mode: {mode}")


def compute_features(verifier: SignatureVerifier, image_paths: List[str], need_cleaning: bool, cleaning_passes: int) -> Dict[str, np.ndarray]:
    # Deduplicate while preserving order
    seen = set()
    unique_paths = []
    for p in image_paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    feats, _ = verifier.run_inference(unique_paths, need_cleaning=need_cleaning, cleaning_passes=cleaning_passes)
    # Map path -> feature vector
    path_to_feat = {p: feats[i] for i, p in enumerate(unique_paths)}
    return path_to_feat


def distance_and_pred(f1: np.ndarray, f2: np.ndarray, threshold: float) -> Tuple[float, int, float]:
    # Cosine distance via normalized features: lower is more similar
    # Prediction: 1 if distance < threshold
    from signature_utils import Matcher
    m = Matcher(index_dim=f1.shape[-1])
    dist = m.cosine_distance(f1, f2)
    pred = 1 if dist < threshold else 0
    # Map to score in [0,1]
    score = 1.0 - float(dist)
    if score < 0.0:
        score = 0.0
    if score > 1.0:
        score = 1.0
    return dist, pred, score


def write_csv(records: List[dict], csv_path: str) -> str:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ["sign1_name", "sign2_name", "pair_type", "match", "generated_score", "predicted", "distance"]

    def _write_all(fobj):
        # Write pairs
        writer = csv.DictWriter(fobj, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)
        # Blank line and confusion matrix in 0/1 form
        fobj.write("\n")
        cm = [[0, 0], [0, 0]]
        for r in records:
            t = int(r["match"]) ; p = int(r["predicted"])
            if t in (0,1) and p in (0,1):
                cm[t][p] += 1
        w = csv.writer(fobj)
        w.writerow(["confusion_matrix"])
        w.writerow(["", "pred_0", "pred_1"])  # header for CM
        w.writerow(["true_0", cm[0][0], cm[0][1]])
        w.writerow(["true_1", cm[1][0], cm[1][1]])

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            _write_all(f)
        return csv_path
    except PermissionError as e:
        alt = _fallback_path(csv_path)
        print(f"Could not write CSV to {csv_path} (PermissionError). Is it open? Writing to fallback: {alt}. {e}")
        with open(alt, "w", newline="", encoding="utf-8") as f:
            _write_all(f)
        return alt


def write_excel(records: List[dict], xlsx_path: str) -> bool:
    # Use pandas if available; otherwise emit a helpful message
    try:
        import pandas as pd
    except ImportError:
        print("pandas is not installed. Skipping Excel report. Install with: pip install pandas openpyxl")
        return False

    try:
        os.makedirs(os.path.dirname(xlsx_path), exist_ok=True)
        df = pd.DataFrame(records)

        # Confusion matrix 2x2 with counts
        y_true = df["match"].astype(int).values
        y_pred = df["predicted"].astype(int).values
        cm = np.zeros((2, 2), dtype=int)
        for t, p in zip(y_true, y_pred):
            if t in (0, 1) and p in (0, 1):
                cm[t, p] += 1

        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="pairs", index=False)
            # Build a small DataFrame for CM with labels
            cm_df = pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])
            cm_df.to_excel(writer, sheet_name="confusion_matrix")
        return True
    except PermissionError as e:
        print(f"Could not write Excel to {xlsx_path} (PermissionError). Is it open? Skipping. {e}")
        return False
    except Exception as e:
        print(f"Could not write Excel to {xlsx_path}. Skipping. {e}")
        return False


def write_confusion_csv(records: List[dict], csv_path: str) -> str:
    # Build 2x2 confusion matrix counts with 0/1
    y_true = [int(r["match"]) for r in records]
    y_pred = [int(r["predicted"]) for r in records]
    cm = [[0, 0], [0, 0]]  # rows true(0/1), cols pred(0/1)
    for t, p in zip(y_true, y_pred):
        if t in (0, 1) and p in (0, 1):
            cm[t][p] += 1
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["", "pred_0", "pred_1"])  # header
            w.writerow(["true_0", cm[0][0], cm[0][1]])
            w.writerow(["true_1", cm[1][0], cm[1][1]])
        return csv_path
    except PermissionError as e:
        alt = _fallback_path(csv_path)
        print(f"Could not write confusion CSV to {csv_path} (PermissionError). Is it open? Writing to fallback: {alt}. {e}")
        with open(alt, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["", "pred_0", "pred_1"])  # header
            w.writerow(["true_0", cm[0][0], cm[0][1]])
            w.writerow(["true_1", cm[1][0], cm[1][1]])
        return alt



def main():
    parser = argparse.ArgumentParser(description="Evaluate signature matching (genuine vs forged) with GPU support.")
    # Dataset choice
    parser.add_argument("--dataset-choice", choices=["default", "bh-hindi-1", "bh-hindi-2", "bh-hindi-3", "bh-hindi-all"], default="default",
                        help="Select dataset source: default uses --genuine-dir/--forged-dir; bh-hindi-* uses dataset/BHSig260-Hindi/<subset>(s)")
    parser.add_argument("--bh-root", default="dataset/BHSig260-Hindi", help="Root directory for BHSig260-Hindi")
    # Default dataset dirs (used when --dataset-choice=default)
    parser.add_argument("--genuine-dir", default="dataset/genuine", help="Directory with genuine signature images")
    parser.add_argument("--forged-dir", default="dataset/forged", help="Directory with forged signature images")

    parser.add_argument("--extractor-model-path", default="models/extractor/metric", help="Path to extractor model")
    parser.add_argument("--cleaner-model-path", default=None, help="Path to cleaner model (optional)")
    parser.add_argument("--cleaning-passes", type=int, default=1, help="Cleaner passes if cleaner is provided")
    parser.add_argument("--use-gpu", action="store_true", help="Enable GPU if available (TensorFlow must be GPU-enabled)")
    parser.add_argument("--threshold", type=float, default=0.18, help="Cosine distance threshold: < threshold => match")
    # Pairing strategy
    parser.add_argument("--genuine-mode", choices=["per_subject", "all", "random_n"], default="all",
                        help="Genuine pairing strategy: per_subject (1 pair per subject), all (all combinations), random_n (random across subjects, requires --num-genuine-pairs)")
    parser.add_argument("--forged-mode", choices=["per_subject", "all", "random_n"], default="all",
                        help="Forged pairing strategy: per_subject (1 pair per subject), all (all genuine x forged combos per subject), random_n (random across subjects, requires --num-forged-pairs)")
    parser.add_argument("--num-genuine-pairs", type=int, default=0, help="Number of genuine pairs if --genuine-mode=random_n")
    parser.add_argument("--num-forged-pairs", type=int, default=0, help="Number of forged pairs if --forged-mode=random_n")
    # Balancing options
    parser.add_argument("--balanced", action="store_true", help="If set, balance positive (genuine) and negative (forged) pairs by subsampling equally")
    parser.add_argument("--pairs-per-class", type=int, default=0, help="If >0 with --balanced, number of pairs to keep per class; default uses the min available")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-csv", default="outputs/eval_pairs.csv", help="Path to write single CSV (pairs + confusion matrix)")
    parser.add_argument("--output-confusion-csv", default="outputs/confusion_matrix.csv", help="(Deprecated) Separate 2x2 confusion matrix CSV; not written by default")
    parser.add_argument("--output-xlsx", default="outputs/eval_report.xlsx", help="Path to write Excel report with confusion matrix")
    args = parser.parse_args()

    # Initialize verifier (GPU is controlled inside SignatureVerifier by CUDA_VISIBLE_DEVICES)
    verifier = SignatureVerifier(
        extractor_model_path=args.extractor_model_path,
        cleaner_model_path=args.cleaner_model_path,
        use_gpu=args.use_gpu,
    )

    # Discover data based on dataset choice
    if args.dataset_choice == "default":
        genuine_paths = list_images(args.genuine_dir)
        forged_paths = list_images(args.forged_dir)
        gen_map = build_subject_map(genuine_paths)
        forg_map = build_subject_map(forged_paths)
    else:
        # BHSig260-Hindi variants
        if args.dataset_choice == "bh-hindi-1":
            subsets = ["1"]
        elif args.dataset_choice == "bh-hindi-2":
            subsets = ["2"]
        elif args.dataset_choice == "bh-hindi-3":
            subsets = ["3"]
        else:
            subsets = ["1", "2", "3"]
        all_paths = list_images_bhsig(args.bh_root, subsets)
        genuine_paths, forged_paths = split_genuine_forged_bhsig(all_paths)
        gen_map = build_subject_map_bhsig(genuine_paths)
        forg_map = build_subject_map_bhsig(forged_paths)

    # Build pairs based on selected strategies
    gen_pairs = genuine_pairs_by_mode(gen_map, mode=args.genuine_mode, num_pairs=args.num_genuine_pairs, seed=args.seed)
    forg_pairs = forged_pairs_by_mode(gen_map, forg_map, mode=args.forged_mode, num_pairs=args.num_forged_pairs, seed=args.seed)

    # Optionally balance classes
    if args.balanced:
        rng = random.Random(args.seed)
        k = min(len(gen_pairs), len(forg_pairs))
        if args.pairs_per_class > 0:
            k = min(k, args.pairs_per_class)
        if len(gen_pairs) > k:
            gen_pairs = rng.sample(gen_pairs, k)
        if len(forg_pairs) > k:
            forg_pairs = rng.sample(forg_pairs, k)

    if not gen_pairs and not forg_pairs:
        raise RuntimeError("No pairs could be formed. Check dataset structure. Choose a different dataset or pairing mode.")

    all_pairs = gen_pairs + forg_pairs

    # Compute features in one pass
    unique_images = []
    for p1, p2, _ in all_pairs:
        unique_images.append(p1)
        unique_images.append(p2)
    path_to_feat = compute_features(
        verifier,
        unique_images,
        need_cleaning=bool(args.cleaner_model_path),
        cleaning_passes=args.cleaning_passes,
    )

    # Score pairs
    records = []
    for p1, p2, y in all_pairs:
        f1 = path_to_feat[p1]
        f2 = path_to_feat[p2]
        dist, pred, score = distance_and_pred(f1, f2, args.threshold)
        rec = {
            "sign1_name": os.path.basename(p1),
            "sign2_name": os.path.basename(p2),
            "pair_type": "genuine_vs_genuine" if int(y) == 1 else "genuine_vs_forged",
            "match": int(y),
            "generated_score": float(score),
            "predicted": int(pred),
            "distance": float(dist),
        }
        records.append(rec)

    # Save outputs
    csv_path_used = write_csv(records, args.output_csv)
    # No separate confusion CSV; included inside the single CSV
    excel_ok = write_excel(records, args.output_xlsx)

    # Summary to stdout
    total = len(records)
    correct = sum(1 for r in records if r["match"] == r["predicted"])
    acc = correct / total if total else 0.0
    print(f"Wrote CSV to {csv_path_used}")
    if excel_ok:
        print(f"Wrote Excel to {args.output_xlsx}")
    else:
        print("Excel report was skipped (see message above)")
    print(f"Pairs: {total}, Accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()

