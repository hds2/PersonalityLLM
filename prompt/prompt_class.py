import pickle
import pandas as pd
from pathlib import Path

# =========================
# USER SETTINGS (EDIT HERE)
# =========================
PKL_PATH = r"D:/code/Code/LLMs_Personality/data_files/data.pkl"
OUT_BASE = Path(r"D:/code/code-Experiment1")

DATASET = "opva"           # "opva" / "prolific" / "both"
DIMENSION = "all"          # "all" or one valid dimension for the selected dataset(s)
QUESTION_TYPE = "factors"  # "factors" / "facets" / "facets_factors" / "generic_only"
INFO = True                # include per-question mapping hints or not

OUTPUT_MODE = "combined"   # "separate" or "combined"
SAVE_AS_PKL = True
SAVE_AS_CSV = False


# =========================
# DATASET SPECS (PROMPT-ONLY)
# =========================
DATASET_SPECS = {
    "opva": {
        "transcripts_key": "transcripts_opva",
        "meta_key": "meta_opva",
        "out_subdir": "opva-prompt",
        "dimensions": ["Conscientiousness", "Extraversion"],
    },
    "prolific": {
        "transcripts_key": "transcripts_prolific",
        "meta_key": "meta_prolific",
        "out_subdir": "prolific-prompt",
        "dimensions": ["Agreeableness", "Conscientiousness", "Extraversion", "Honesty-Humility"],
    },
}


# =========================
# HELPERS
# =========================
def safe_filename(s: str) -> str:
    """Make a safe filename token."""
    return "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in s)


def save_df(df: pd.DataFrame, out_path: Path, save_pkl: bool, save_csv: bool) -> None:
    """Save DataFrame as .pkl and/or .csv."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_pkl:
        df.to_pickle(out_path.with_suffix(".pkl"))
    if save_csv:
        df.to_csv(out_path.with_suffix(".csv"), index=False, encoding="utf-8")


# =========================
# PROMPT BUILDERS
# =========================
def build_prompt(
    transcript: pd.Series,
    meta: dict,
    question_type: str,
    dataset: str,
    info: bool,
    dimensions: list[str],
) -> str:
    """
    Build a single prompt for one participant.
    If `dimensions` contains multiple entries, the output template will contain multiple lines,
    e.g., "Conscientiousness: rating ...\nExtraversion: rating ...".
    """
    if question_type in ("factors", "facets_factors"):
        if "num_factors" not in meta:
            raise KeyError("meta['num_factors'] is missing.")
        keys = ", ".join(sorted(set(meta.get("questions_key_personality", {}).values())))
    else:
        if "num_facets" not in meta:
            raise KeyError("meta['num_facets'] is missing.")
        keys = ", ".join(sorted(set(meta.get("questions_key_facet", {}).values())))

    dims_str = ", ".join(dimensions)

    t1 = (
        "For each question, I can give you the indication (but not strongly constrained by) "
        f"about what is the corresponding {'facet' if question_type == 'facets_factors' else question_type[:-1]} this question is related to. "
    )
    t2 = (
        "The person also answers 2 generic questions which do not relate to a specific factor of personality. "
        "You can also use this information to rate his or her personality."
    )

    head = (
        "You are a psychologist in personality research. Suppose there are three rating levels, 'high', 'medium', and 'low'. "
        "The 'low' rating ranges from 1.5-3, the 'medium' rating ranges from 2.5-3.5, and the 'high' rating ranges from 3.0-4.5. "
        "Could you rate the personality score of the person based on the answer to the following questions? "
        "According to the HEXCO personality model, please re-score the personality score for the following dimension(s): "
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
            if question_type == "factors":
                rel = meta.get("questions_key_personality", {}).get(qk, "")
                q_info = f"\nThis is a question related to the factor of {rel}."
            elif question_type == "facets_factors":
                rel = meta.get("questions_key_facet", {}).get(qk, "")
                q_info = f"\nThis is a question related to the facet of {rel}."
            else:
                rel = meta.get("questions_key_facet", {}).get(qk, "")
                q_info = f"\nThis is a question related to the facet of {rel}."

        q_num = qk[1:]
        body_parts.append(f"Question {q_num}: {q_text}\nAnswer: {ans}{q_info}\n")

    template_lines = "".join([f"{d}: rating (ranging should high/medium/low)\n" for d in dimensions])
    tail = (
        "Please answer with the template:\n"
        + template_lines +
        "Please strictly follow the scoring classification template for output. "
        "Only the classification rank of the rating is output. "
        "Only the results need to be output, not the reasons. "
        "The rating should be overall ratings instead of for each question."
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
    """
    Build a DataFrame with columns: participantid, question
    Each row corresponds to one participant.
    """
    if "participantid" not in transcripts.columns:
        raise KeyError("transcripts must contain a 'participantid' column.")

    rows = []
    for i in range(len(transcripts)):
        t = transcripts.iloc[i]
        prompt = build_prompt(t, meta, question_type, dataset, info, dimensions)
        rows.append({"participantid": t["participantid"], "question": prompt})

    return pd.DataFrame(rows, columns=["participantid", "question"])


# =========================
# MAIN
# =========================
def main():
    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)

    datasets_to_run = ["opva", "prolific"] if DATASET == "both" else [DATASET]
    for ds in datasets_to_run:
        if ds not in DATASET_SPECS:
            raise ValueError(f"Invalid dataset '{ds}'. Allowed: {list(DATASET_SPECS.keys())}")

        spec = DATASET_SPECS[ds]
        transcripts = data[spec["transcripts_key"]]
        meta = data[spec["meta_key"]]

        # Determine dimensions to include
        dims = spec["dimensions"] if DIMENSION == "all" else [DIMENSION]
        for d in dims:
            if d not in spec["dimensions"]:
                raise ValueError(f"Invalid dimension '{d}' for dataset '{ds}'. Allowed: {spec['dimensions']}")

        out_dir = OUT_BASE / spec["out_subdir"]

        if OUTPUT_MODE == "separate":
            # One file per dimension; each prompt asks for exactly one dimension
            for dim in dims:
                df_questions = build_questions_df(
                    transcripts=transcripts,
                    meta=meta,
                    question_type=QUESTION_TYPE,
                    dataset=ds,
                    info=INFO,
                    dimensions=[dim],
                )
                out_name = f"questions_{QUESTION_TYPE}_class_{safe_filename(dim)}"
                out_path = out_dir / out_name
                save_df(df_questions, out_path, SAVE_AS_PKL, SAVE_AS_CSV)

                print(f"[OK] Dataset={ds}, Mode=separate, Dimension={dim}, QuestionType={QUESTION_TYPE}, Info={INFO}")
                if SAVE_AS_PKL:
                    print(f"     Saved PKL: {out_path.with_suffix('.pkl')}")
                if SAVE_AS_CSV:
                    print(f"     Saved CSV: {out_path.with_suffix('.csv')}")

        elif OUTPUT_MODE == "combined":
            # One file for multiple dimensions; each prompt asks for all dimensions in `dims`
            df_questions = build_questions_df(
                transcripts=transcripts,
                meta=meta,
                question_type=QUESTION_TYPE,
                dataset=ds,
                info=INFO,
                dimensions=dims,
            )
            dims_token = "ALL" if DIMENSION == "all" else safe_filename("_".join(dims))
            out_name = f"questions_{QUESTION_TYPE}_class_{dims_token}"
            out_path = out_dir / out_name
            save_df(df_questions, out_path, SAVE_AS_PKL, SAVE_AS_CSV)

            print(f"[OK] Dataset={ds}, Mode=combined, Dimensions={dims}, QuestionType={QUESTION_TYPE}, Info={INFO}")
            if SAVE_AS_PKL:
                print(f"     Saved PKL: {out_path.with_suffix('.pkl')}")
            if SAVE_AS_CSV:
                print(f"     Saved CSV: {out_path.with_suffix('.csv')}")

        else:
            raise ValueError("OUTPUT_MODE must be 'separate' or 'combined'.")


if __name__ == "__main__":
    main()
