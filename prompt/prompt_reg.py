import pickle
import pandas as pd
import os
import re
from pathlib import Path

# =========================
# USER SETTINGS (EDIT HERE)
# =========================
PKL_PATH = r"/root/autodl-tmp/data.pkl"

SELECT_DATASET = "opva"              # "opva" or "prolific"
SELECT_DIMENSIONS = "all"            # "all" or e.g. "Conscientiousness" or "Extraversion,Conscientiousness"
QUESTION_TYPE = "factors"            # "factors" / "facets" / "facets_factors" / "generic_only"
INFO = True                          # include per-question mapping hints or not
OUTPUT_MODE = "separate"             # "separate" or "combined"

# This tag is only used for output filename (and can match your run size like 120/150)
RUN_TAG = "120"

# Where your classification-answer txt files are stored (per dimension).
# Each file should be named "<participantid>.txt".
# The script will extract the FIRST match of: high/medium/low (case-insensitive).
ANSWER_DIRS = {
    # OPVA example (adjust paths to your real folders)
    "Conscientiousness": r"/root/autodl-tmp/output_data/Gemma2/class/Conscientiousness/answers_opva_factors_120/",
    "Extraversion": r"/root/autodl-tmp/output_data/Gemma2/class/Extraversion/answers_opva_factors_120/",
    # Prolific example (adjust if needed)
    # "Agreeableness": r"/root/autodl-tmp/output_data/.../class/Agreeableness/answers_prolific_factors_150/",
    # "Honesty-Humility": r"/root/autodl-tmp/output_data/.../class/Honesty-Humility/answers_prolific_factors_150/",
}

# Output folder (will create if not exists)
OUT_BASE = Path(r"/root/autodl-tmp")


# =========================
# DATASET SPECS (PROMPT GENERATION)
# =========================
DATASET_SPECS = {
    "opva": {
        "transcripts_key": "transcripts_opva",
        "meta_key": "meta_opva",
        "out_subdir": "opva-promt",
        "dimensions": ["Conscientiousness", "Extraversion"],
    },
    "prolific": {
        "transcripts_key": "transcripts_prolific",
        "meta_key": "meta_prolific",
        "out_subdir": "prolific-promt",
        "dimensions": ["Agreeableness", "Conscientiousness", "Extraversion", "Honesty-Humility"],
    },
}


# =========================
# HELPERS
# =========================
def safe_name(s: str) -> str:
    """Sanitize a string for safe use in filenames."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", s)


def parse_dimensions(spec_dims, select_dimensions: str):
    """
    Parse dimension selection:
      - "all" -> all dimensions for this dataset
      - "Extraversion" -> single
      - "Extraversion,Conscientiousness" -> multiple
    """
    s = select_dimensions.strip()
    if s.lower() == "all":
        return list(spec_dims)

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("SELECT_DIMENSIONS is empty.")

    for p in parts:
        if p not in spec_dims:
            raise ValueError(f"Invalid dimension '{p}'. Allowed: {spec_dims}")

    return parts


def extract_label_from_text(content: str):
    """Extract the first label match: high/medium/low (case-insensitive)."""
    pattern = r"\b(high|medium|low)\b"
    m = re.search(pattern, content, flags=re.IGNORECASE)
    return m.group(1).lower() if m else None


def load_forecast_labels(answer_dir: str):
    """
    Read all *.txt files under answer_dir and return:
      dict { participantid(str) -> label(str) }
    """
    labels = {}
    if not os.path.isdir(answer_dir):
        raise FileNotFoundError(f"Answer directory not found: {answer_dir}")

    for fn in os.listdir(answer_dir):
        if not fn.endswith(".txt"):
            continue
        pid = os.path.splitext(fn)[0]
        fp = os.path.join(answer_dir, fn)
        try:
            with open(fp, "r", encoding="utf-8") as f:
                content = f.read()
            lab = extract_label_from_text(content)
            if lab is not None:
                labels[str(pid)] = lab
        except Exception:
            continue

    return labels


def build_prompt(
    transcript: pd.Series,
    meta: dict,
    question_type: str,
    dataset: str,
    info: bool,
    dimensions: list[str],
) -> str:
    """
    Build a single prompt string for one participant.
    The participant row MUST contain prior label columns for each requested dimension.
    """
    if question_type in ("factors", "facets_factors"):
        if "num_factors" not in meta:
            raise KeyError("meta['num_factors'] is missing.")
        keys = ", ".join(sorted(set(meta.get("questions_key_personality", {}).values())))
        rel_map = meta.get("questions_key_personality", {})
        rel_label = "factor"
    else:
        if "num_facets" not in meta:
            raise KeyError("meta['num_facets'] is missing.")
        keys = ", ".join(sorted(set(meta.get("questions_key_facet", {}).values())))
        rel_map = meta.get("questions_key_facet", {})
        rel_label = "facet"

    dims_str = ", ".join(dimensions)

    prior_parts = []
    for d in dimensions:
        prior_val = transcript.get(d, "")
        prior_parts.append(f"{d}={prior_val}")
    prior_str = ", ".join(prior_parts)

    t1 = (
        "For each question, I can give you the indication (but not strongly constrained by) "
        f"about what is the corresponding {('facet' if question_type == 'facets_factors' else rel_label)} this question is related to. "
    )
    t2 = (
        "The person also answers 2 generic questions which do not relate to a specific factor of personality. "
        "You can also use this information to rate his or her personality."
    )

    head = (
        "You are a psychologist in personality research. "
        "Suppose you know the following prior classification ratings: "
        f"{prior_str}. "
        "Suppose it has three rating levels, 'high', 'medium', and 'low'. "
        "The 'low' rating ranges from 1.5-3, the 'medium' rating ranges from 2.5-3.5, and the 'high' rating ranges from 3.0-4.5. "
        "Could you re-score the personality score of the person based on the answers below? "
        "According to the HEXACO personality model, please output numeric scores (1.0-5.0) for the following dimension(s): "
        f"{dims_str}. "
        f"(reference set: {keys}). "
        f"{t1 if info else ''}"
        f"{t2 if (dataset == 'prolific' and question_type != 'generic_only') else ''}"
        "\n"
    )

    q_dict = meta.get("questions", {})
    if not isinstance(q_dict, dict) or len(q_dict) == 0:
        raise KeyError("meta['questions'] is missing or empty.")

    qkeys = [f"q{i}" for i in range(1, len(q_dict) + 1)]
    body_parts = []

    for qk in qkeys:
        q_text = q_dict.get(qk, "")
        ans = transcript.get(qk, "")

        q_info = ""
        if info:
            rel = rel_map.get(qk, "")
            q_info = f"\nThis is a question related to the {rel_label} of {rel}."

        q_num = qk[1:]
        body_parts.append(f"Question {q_num}: {q_text}\nAnswer: {ans}{q_info}\n")

    template_lines = "".join([f"{d}: rating (rating from 1.0-5.0)\n" for d in dimensions])
    tail = (
        "Please answer with the template:\n"
        + template_lines +
        "Only the results need to be output, not the reasons. "
        "The rating should be overall ratings instead of for each question. "
        "The rating should be between 1.5 and 4.5. "
        "Please do not overrate or underrate and do not base your ratings on previous questions."
    )

    return head + "".join(body_parts) + tail


def build_questions_df(
    transcripts: pd.DataFrame,
    meta: dict,
    question_type: str,
    dataset: str,
    info: bool,
    dimensions: list[str],
) -> pd.DataFrame:
    """Build a DataFrame with columns: participantid, question."""
    if "participantid" not in transcripts.columns:
        raise KeyError("transcripts must contain a 'participantid' column.")

    rows = []
    for i in range(len(transcripts)):
        t = transcripts.iloc[i]
        prompt = build_prompt(t, meta, question_type, dataset, info, dimensions)
        rows.append({"participantid": t["participantid"], "question": prompt})

    return pd.DataFrame(rows, columns=["participantid", "question"])


def save_questions(df: pd.DataFrame, out_path: Path):
    """Save as pickle DataFrame."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_path)


# =========================
# MAIN
# =========================
def main():
    if SELECT_DATASET not in DATASET_SPECS:
        raise ValueError(f"Invalid dataset '{SELECT_DATASET}'. Allowed: {list(DATASET_SPECS.keys())}")

    spec = DATASET_SPECS[SELECT_DATASET]
    dims_to_run = parse_dimensions(spec["dimensions"], SELECT_DIMENSIONS)

    # Load pickle
    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)

    transcripts = data[spec["transcripts_key"]].copy()
    meta = data[spec["meta_key"]]

    # Normalize participantid for consistent joining
    transcripts["participantid"] = transcripts["participantid"].astype(str)

    # Load forecast labels for each requested dimension, then merge into transcripts
    forecast_df = pd.DataFrame({"participantid": transcripts["participantid"].unique()})
    forecast_df["participantid"] = forecast_df["participantid"].astype(str)

    for dim in dims_to_run:
        if dim not in ANSWER_DIRS:
            raise KeyError(f"Missing ANSWER_DIRS mapping for dimension '{dim}'.")

        labels = load_forecast_labels(ANSWER_DIRS[dim])
        tmp = pd.DataFrame({"participantid": list(labels.keys()), dim: list(labels.values())})
        tmp["participantid"] = tmp["participantid"].astype(str)
        forecast_df = forecast_df.merge(tmp, how="inner", on="participantid")

    # Keep only participants that have labels for all selected dims
    transcripts = transcripts.merge(forecast_df, how="inner", on="participantid")
    transcripts.reset_index(drop=True, inplace=True)

    out_dir = OUT_BASE / spec["out_subdir"]

    if OUTPUT_MODE == "separate":
        for dim in dims_to_run:
            df_q = build_questions_df(
                transcripts=transcripts,
                meta=meta,
                question_type=QUESTION_TYPE,
                dataset=SELECT_DATASET,
                info=INFO,
                dimensions=[dim],
            )
            out_path = out_dir / f"questions_{QUESTION_TYPE}_reg_{safe_name(dim)}-{RUN_TAG}.pkl"
            save_questions(df_q, out_path)
            print(f"[OK] Mode=separate Dataset={SELECT_DATASET} Dimension={dim} Rows={len(df_q)} Saved={out_path}")

    elif OUTPUT_MODE == "combined":
        df_q = build_questions_df(
            transcripts=transcripts,
            meta=meta,
            question_type=QUESTION_TYPE,
            dataset=SELECT_DATASET,
            info=INFO,
            dimensions=dims_to_run,
        )
        dims_token = "ALL" if SELECT_DIMENSIONS.strip().lower() == "all" else safe_name("_".join(dims_to_run))
        out_path = out_dir / f"questions_{QUESTION_TYPE}_reg_{dims_token}-{RUN_TAG}.pkl"
        save_questions(df_q, out_path)
        print(f"[OK] Mode=combined Dataset={SELECT_DATASET} Dimensions={dims_to_run} Rows={len(df_q)} Saved={out_path}")

    else:
        raise ValueError("OUTPUT_MODE must be 'separate' or 'combined'.")


if __name__ == "__main__":
    main()
