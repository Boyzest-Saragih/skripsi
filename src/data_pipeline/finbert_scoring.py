"""Resumable FinBERT sentiment scoring pipeline aligned with Bab 3.4."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG

REQUIRED_SENTIMENT_COLUMNS: tuple[str, ...] = (
    "TIMESTAMP_UTC",
    "P_positif",
    "P_negatif",
    "P_netral",
    "Skor_Si",
    "Polaritas_Dominan",
)

_MEDIA_SUFFIX_RE = re.compile(
    r"\s*[-|–|—]\s*(Reuters|Bloomberg|CNBC|Forbes|Wall Street Journal|WSJ|FT|Financial Times)\s*$",
    flags=re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_ENTITY_RE = re.compile(r"&[a-zA-Z0-9#]+;")
_WHITESPACE_RE = re.compile(r"\s+")

_TITLE_CANDIDATES: tuple[str, ...] = (
    "FinalTitle",
    "ScrapedTitle",
    "headline",
    "Headline",
    "title",
    "Title",
)


def clean_headline(text: object) -> str:
    """Apply Bab 3.4 light headline cleaning while preserving financial punctuation/numbers."""
    if not isinstance(text, str):
        return ""
    cleaned = _HTML_TAG_RE.sub("", text)
    cleaned = _HTML_ENTITY_RE.sub(" ", cleaned)
    cleaned = _MEDIA_SUFFIX_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def resolve_finbert_label_indices(id2label: dict[Any, str]) -> tuple[int, int, int]:
    """Resolve (pos_idx, neg_idx, neu_idx) case-insensitively from model config id2label."""
    normalized: dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        normalized[str(raw_label).strip().lower()] = int(raw_idx)

    required = ("positive", "negative", "neutral")
    missing = [lbl for lbl in required if lbl not in normalized]
    if missing:
        raise ValueError(
            f"Missing FinBERT labels {missing} in model id2label={id2label!r}"
        )
    return normalized["positive"], normalized["negative"], normalized["neutral"]


def detect_title_column(df: pd.DataFrame, title_col: str | None = None) -> str:
    """Return explicit or auto-detected headline column name."""
    if title_col is not None:
        if title_col not in df.columns:
            raise ValueError(
                f"Specified title_col={title_col!r} not found. Available: {list(df.columns)}"
            )
        return title_col

    for candidate in _TITLE_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"No headline column found. Checked {_TITLE_CANDIDATES}; available: {list(df.columns)}"
    )


def summarize_sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Build Bab 3 Table 3.8 sentiment distribution summary DataFrame."""
    total_count = len(df)
    rows: list[dict[str, Any]] = []

    for label in ("Positif", "Negatif", "Netral"):
        sub = df.loc[df["Polaritas_Dominan"] == label, "Skor_Si"]
        count = int(len(sub))
        pct = (count / total_count * 100.0) if total_count > 0 else 0.0
        mean_val = float(sub.mean()) if count > 0 else 0.0
        std_val = float(sub.std()) if count > 1 else 0.0
        rows.append(
            {
                "Kategori Polaritas Dominan": f"Sentimen {label}",
                "Jumlah Artikel Berita": count,
                "Persentase (%)": f"{pct:.2f}%",
                "Rata-Rata Skor Si": f"{mean_val:+.4f}",
                "Simpangan Baku Skor Si": f"{std_val:.4f}",
            }
        )

    total_mean = float(df["Skor_Si"].mean()) if total_count > 0 else 0.0
    total_std = float(df["Skor_Si"].std()) if total_count > 1 else 0.0
    rows.append(
        {
            "Kategori Polaritas Dominan": "Total / Keseluruhan",
            "Jumlah Artikel Berita": int(total_count),
            "Persentase (%)": "100.00%" if total_count > 0 else "0.00%",
            "Rata-Rata Skor Si": f"{total_mean:+.4f}",
            "Simpangan Baku Skor Si": f"{total_std:.4f}",
        }
    )
    return pd.DataFrame(rows)


def _score_texts_chunk(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    device: Any,
    label_indices: tuple[int, int, int],
    max_length: int,
    batch_size: int,
    use_fp16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run frozen FinBERT inference over a chunk of cleaned headlines."""
    import torch
    from tqdm.auto import tqdm

    pos_idx, neg_idx, neu_idx = label_indices
    n = len(texts)
    p_pos = np.empty(n, dtype=np.float32)
    p_neg = np.empty(n, dtype=np.float32)
    p_neu = np.empty(n, dtype=np.float32)

    amp_enabled = bool(use_fp16 and device.type == "cuda")

    with torch.inference_mode():
        for start in tqdm(
            range(0, n, batch_size),
            desc="FinBERT batch",
            leave=False,
        ):
            end = min(start + batch_size, n)
            batch_texts = texts[start:end]
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}

            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
            else:
                logits = model(**inputs).logits

            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            p_pos[start:end] = probs[:, pos_idx]
            p_neg[start:end] = probs[:, neg_idx]
            p_neu[start:end] = probs[:, neu_idx]

    return p_pos, p_neg, p_neu


def _is_valid_sentiment_output(output_path: Path, expected_rows: int) -> bool:
    """Return True if output parquet exists, has required columns, and matches row count."""
    if not output_path.exists():
        return False
    try:
        df_check = pd.read_parquet(output_path, columns=list(REQUIRED_SENTIMENT_COLUMNS))
    except Exception:
        return False
    if len(df_check) != expected_rows:
        return False
    if df_check["Skor_Si"].isna().any():
        return False
    return True


def run_finbert_scoring(
    input_path: str | Path,
    output_path: str | Path,
    checkpoint_dir: str | Path | None = None,
    title_col: str | None = None,
    model_name: str = DEFAULT_CONFIG.finbert_model_name,
    max_length: int = DEFAULT_CONFIG.finbert_max_length,
    batch_size: int = DEFAULT_CONFIG.finbert_batch_size,
    chunk_size: int = DEFAULT_CONFIG.finbert_chunk_size,
    use_fp16: bool = True,
    force: bool = False,
    cleanup_checkpoints: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run resumable FinBERT sentiment scoring and save output parquet atomically.

    Idempotent: if ``output_path`` already exists and passes schema + row-count checks
    (and ``force=False``), scoring is skipped and the cached output is returned.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    if not in_path.exists():
        raise FileNotFoundError(f"Input GDELT parquet not found: {in_path}")

    df_input = pd.read_parquet(in_path)
    expected_rows = len(df_input)

    if not force and _is_valid_sentiment_output(out_path, expected_rows):
        print(
            f"[SKIP] Valid FinBERT sentiment file already exists: {out_path} "
            f"({expected_rows:,} rows)."
        )
        df_cached = pd.read_parquet(out_path)
        summary = summarize_sentiment_distribution(df_cached)
        return df_cached, summary

    resolved_title_col = detect_title_column(df_input, title_col=title_col)
    print(
        f"Loaded {expected_rows:,} rows from {in_path}. "
        f"Using headline column: '{resolved_title_col}'."
    )

    if checkpoint_dir is None:
        ckpt_dir = out_path.parent / f".{out_path.stem}_chunks"
    else:
        ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import so pure preprocessing/time-decay tests do not require PyTorch.
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"FinBERT device: {device} | FP16 autocast: {bool(use_fp16 and device.type == 'cuda')}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    label_indices = resolve_finbert_label_indices(model.config.id2label)
    print(
        f"Model '{model_name}' loaded. Resolved label indices "
        f"(pos, neg, neu) = {label_indices} from {model.config.id2label}."
    )

    n_chunks = (expected_rows + chunk_size - 1) // chunk_size
    chunk_paths: list[Path] = []
    polarity_names = np.array(["Positif", "Negatif", "Netral"], dtype=object)

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, expected_rows)
        chunk_path = ckpt_dir / f"chunk_{chunk_idx:04d}.parquet"
        chunk_paths.append(chunk_path)

        expected_chunk_len = end - start
        if not force and chunk_path.exists():
            try:
                existing_len = len(pd.read_parquet(chunk_path, columns=["Skor_Si"]))
            except Exception:
                existing_len = -1
            if existing_len == expected_chunk_len:
                print(
                    f"  [RESUME] Chunk {chunk_idx + 1}/{n_chunks} "
                    f"({start:,}-{end:,}) already completed."
                )
                continue

        print(
            f"  [SCORE] Chunk {chunk_idx + 1}/{n_chunks} "
            f"({start:,}-{end:,}, n={expected_chunk_len:,})..."
        )
        raw_titles = df_input[resolved_title_col].iloc[start:end].tolist()
        cleaned_titles = [clean_headline(t) for t in raw_titles]

        p_pos, p_neg, p_neu = _score_texts_chunk(
            texts=cleaned_titles,
            tokenizer=tokenizer,
            model=model,
            device=device,
            label_indices=label_indices,
            max_length=max_length,
            batch_size=batch_size,
            use_fp16=use_fp16,
        )
        probs_stack = np.stack([p_pos, p_neg, p_neu], axis=1)
        dominant = polarity_names[np.argmax(probs_stack, axis=1)]

        chunk_df = pd.DataFrame(
            {
                "Cleaned_Headline": cleaned_titles,
                "P_positif": p_pos,
                "P_negatif": p_neg,
                "P_netral": p_neu,
                "Skor_Si": (p_pos - p_neg).astype(np.float32),
                "Polaritas_Dominan": dominant,
            }
        )
        tmp_chunk = chunk_path.with_suffix(".parquet.tmp")
        chunk_df.to_parquet(tmp_chunk, index=False)
        os.replace(tmp_chunk, chunk_path)

    print("Concatenating scored chunks...")
    scored_parts = [pd.read_parquet(p) for p in chunk_paths]
    df_scored = pd.concat(scored_parts, ignore_index=True)
    if len(df_scored) != expected_rows:
        raise RuntimeError(
            f"Row count mismatch after merging chunks: {len(df_scored)} != {expected_rows}"
        )

    df_out = pd.concat([df_input.reset_index(drop=True), df_scored], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".parquet.tmp")
    df_out.to_parquet(tmp_out, index=False)
    os.replace(tmp_out, out_path)
    print(f"Saved FinBERT sentiment dataset to: {out_path} ({len(df_out):,} rows)")

    summary = summarize_sentiment_distribution(df_out)
    print("\n=== Tabel 3.8 Distribusi Statistik Skor Sentimen FinBERT ===")
    print(summary.to_string(index=False))

    if cleanup_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)

    return df_out, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run resumable ProsusAI/finbert sentiment scoring on GDELT headlines."
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_CONFIG.drive_data_dir,
        help="Directory containing input parquet and where output parquet will be saved.",
    )
    parser.add_argument(
        "--input-file",
        default=DEFAULT_CONFIG.gdelt_clean_filename,
        help="Input GDELT parquet filename relative to --data-dir.",
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_CONFIG.gdelt_sentiment_filename,
        help="Output sentiment parquet filename relative to --data-dir.",
    )
    parser.add_argument("--title-col", default=None)
    parser.add_argument("--model-name", default=DEFAULT_CONFIG.finbert_model_name)
    parser.add_argument("--max-length", type=int, default=DEFAULT_CONFIG.finbert_max_length)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.finbert_batch_size)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CONFIG.finbert_chunk_size)
    parser.add_argument("--no-fp16", action="store_true", help="Disable CUDA FP16 autocast.")
    parser.add_argument("--force", action="store_true", help="Re-score even if output exists.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    data_dir = Path(args.data_dir)
    run_finbert_scoring(
        input_path=data_dir / args.input_file,
        output_path=data_dir / args.output_file,
        title_col=args.title_col,
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        use_fp16=not args.no_fp16,
        force=args.force,
    )


if __name__ == "__main__":
    main()
