import pickle
import pandas as pd
import json
import random
from pathlib import Path
import re

# =========================
# USER SETTINGS
# =========================
SELECT_DATASET = "prolific"          # "prolific" or "opva"
SELECT_DIMENSION = "all"            # one dim name, "all", or comma-separated dims like "Extraversion,Conscientiousness"
SELECT_RATER = "self"               # "self" or "observer"
NUM = 100                           # number of workers to sample
OUTPUT_MODE = "combined"            # "separate" or "combined"

# =========================
# PATH SETTINGS
# =========================
PKL_PATH = r"D:\code\llms\data_files\data.pkl"
OUT_BASE = Path(r"D:\code\code-Experiment1")

SEED = 42
random.seed(SEED)

# =========================
# DATASET SPECS
# =========================
DATASET_SPECS = {
    "prolific": {
        "ground_truth_key": "ground_truth_prolific",
        "transcripts_key": "transcripts_prolific",
        "meta_key": "meta_prolific",
        "id_col": "id",
        "participant_col": "participantid",
        "dims": ["Agreeableness", "Conscientiousness", "Extraversion", "Honesty-Humility"],
        "score_cols": {
            "observer": {
                "Honesty-Humility": "H_observer",
                "Agreeableness": "A_observer",
                "Conscientiousness": "C_observer",
                "Extraversion": "E_observer",
            },
            "self": {
                "Honesty-Humility": "H_self",
                "Agreeableness": "A_self",
                "Conscientiousness": "C_self",
                "Extraversion": "E_self",
            },
        },
        "out_subdir": "prolific-train-data",
    },
    "opva": {
        "ground_truth_key": "ground_truth_opva",
        "transcripts_key": "transcripts_opva",
        "meta_key": "meta_opva",
        "id_col": "workerId",
        "participant_col": "participantid",
        "dims": ["Extraversion", "Conscientiousness"],
        "score_cols": {
            "observer": {
                "Extraversion": "Extraversion_observer_facet_mean",
                "Conscientiousness": "Conscientiousness_observer_facet_mean",
            },
            "self": {
                "Extraversion": "extra10",
                "Conscientiousness": "consc10",
            },
        },
        "out_subdir": "opva-train-data",
    },
}

# =========================
# UTILITIES
# =========================
def map_rating(score: float) -> str:
    """Map a continuous personality score to a 3-class label."""
    if score >= 3.5 and score <= 5:
        return "high"
    elif score >= 2.5 and score < 3.5:
        return "medium"
    else:
        return "low"


def safe_name(s: str) -> str:
    """Sanitize a string for safe use in filenames."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", s)


def sort_qkeys(qkeys):
    """Sort keys like q1, q2, ..., q10 in natural order."""
    def key_fn(x):
        m = re.search(r"(\d+)$", str(x))
        return (0, int(m.group(1))) if m else (1, str(x))
    return sorted(qkeys, key=key_fn)


def build_instruction(dataset_dims):
    """Build the instruction prompt based on the dataset dimension list."""
    dims_str = ", ".join(dataset_dims)
    return (
        "You are a psychologist in personality research. Could you rate the personality score of the person "
        "based on the answer to the following questions? "
        f"The personality score should be rated according to the HEXACO personality model by {len(dataset_dims)} factors "
        f"(i.e., {dims_str}). "
        "For each question, I can give you the indication (but not strongly constrained by) about what is the corresponding "
        "factor this question is related to. You can also use this information to rate his or her personality."
    )


def parse_dimensions(spec_dims, select_dimension: str):
    """
    Parse dimension selection:
      - "all" -> all dimensions for this dataset
      - "Extraversion" -> single
      - "Extraversion,Conscientiousness" -> multiple
    """
    s = select_dimension.strip()
    if s.lower() == "all":
        return list(spec_dims)

    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("SELECT_DIMENSION is empty.")

    for p in parts:
        if p not in spec_dims:
            raise ValueError(f"Invalid dimension '{p}'. Allowed: {spec_dims}")

    return parts


def validate_selection(dataset_name, dims, rater, output_mode):
    """Validate user selections against dataset specs."""
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Invalid dataset '{dataset_name}'. Use 'prolific' or 'opva'.")

    spec = DATASET_SPECS[dataset_name]

    if rater not in ("self", "observer"):
        raise ValueError("Invalid rater type. Use 'self' or 'observer'.")

    for d in dims:
        if d not in spec["dims"]:
            raise ValueError(f"Invalid dimension '{d}' for dataset '{dataset_name}'. Allowed: {spec['dims']}")
        if d not in spec["score_cols"][rater]:
            raise KeyError(f"Score column mapping not found for Dataset={dataset_name}, Rater={rater}, Dimension={d}.")

    if output_mode not in ("separate", "combined"):
        raise ValueError("OUTPUT_MODE must be 'separate' or 'combined'.")


def sample_workers_shared(ground_truth, id_col, score_cols, n, seed):
    """
    Sample a shared set of workers that have non-missing scores for ALL selected dimensions.
    Returns a dataframe containing [id_col] + score_cols for the sampled workers.
    """
    for c in [id_col] + score_cols:
        if c not in ground_truth.columns:
            raise KeyError(f"Column '{c}' not found in ground_truth.")

    df = ground_truth[[id_col] + score_cols].copy()
    df = df.dropna(subset=[id_col] + score_cols)

    for c in score_cols:
        df[c] = df[c].astype(float).round(2)

    n = min(n, len(df))
    sampled = df.sample(n=n, random_state=seed).copy()
    sampled.reset_index(drop=True, inplace=True)
    return sampled


def build_rows(sampled_df, transcripts_df, meta_dict, dim_name, participant_col):
    """
    Build row-level QA records for the selected dimension.
    Output columns: questions, answers, factors, factors_rate
    """
    q_map = meta_dict.get("questions_key_personality", {})
    q_text = meta_dict.get("questions", {})
    qkeys = sort_qkeys(list(q_text.keys()))

    if participant_col not in transcripts_df.columns:
        raise KeyError(f"Participant column '{participant_col}' not found in transcripts.")

    rows = []
    for i in range(len(sampled_df)):
        wid = sampled_df.loc[i, "workerId"]
        matching = transcripts_df[transcripts_df[participant_col] == wid]
        row0 = matching.iloc[0] if len(matching) > 0 else None

        for qk in qkeys:
            if q_map.get(qk, None) != dim_name:
                continue

            question = q_text.get(qk, None)
            answer = None
            if row0 is not None and qk in transcripts_df.columns:
                answer = row0.get(qk, None)

            rows.append(
                {
                    "questions": question,
                    "answers": answer,
                    "factors": dim_name,
                    "factors_rate": sampled_df.loc[i, dim_name],
                }
            )

    return pd.DataFrame(rows, columns=["questions", "answers", "factors", "factors_rate"])


def to_alpaca_list(df, instruction_text, is_regression):
    """Convert rows to {instruction, input, output} list."""
    out_list = []
    for i in range(len(df)):
        q = df.loc[i, "questions"]
        a = df.loc[i, "answers"]
        factor = df.loc[i, "factors"]
        rate = df.loc[i, "factors_rate"]

        inp = (
            f"Question: {q}\n"
            f"Answer: {a}\n"
            f"This is a question related to the factors of {factor}"
        )

        if is_regression:
            out = f"{factor} rating: {float(rate):.2f}"
        else:
            out = f"{factor} rating: {rate}"

        out_list.append({"instruction": instruction_text, "input": inp, "output": out})

    return out_list


def write_json(path: Path, data_list):
    """Write JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=4)


# =========================
# MAIN
# =========================
def main():
    dims_to_run = parse_dimensions(DATASET_SPECS[SELECT_DATASET]["dims"], SELECT_DIMENSION)
    validate_selection(SELECT_DATASET, dims_to_run, SELECT_RATER, OUTPUT_MODE)

    spec = DATASET_SPECS[SELECT_DATASET]
    rater = SELECT_RATER

    with open(PKL_PATH, "rb") as f:
        data = pickle.load(f)

    ground_truth = data[spec["ground_truth_key"]]
    transcripts = data[spec["transcripts_key"]]
    meta = data[spec["meta_key"]]

    id_col = spec["id_col"]
    participant_col = spec["participant_col"]
    instruction_text = build_instruction(spec["dims"])

    # Build shared sample (same workers across all selected dimensions)
    score_cols = [spec["score_cols"][rater][d] for d in dims_to_run]
    shared_sample = sample_workers_shared(
        ground_truth=ground_truth,
        id_col=id_col,
        score_cols=score_cols,
        n=NUM,
        seed=SEED,
    )

    # Convert shared sample to standardized per-dimension sampled frames
    # Each has columns: workerId, <Dimension>
    sampled_per_dim = {}
    for d in dims_to_run:
        score_col = spec["score_cols"][rater][d]
        tmp = shared_sample[[id_col, score_col]].copy()
        tmp.columns = ["workerId", d]
        sampled_per_dim[d] = tmp

    all_reg = []
    all_class = []

    for d in dims_to_run:
        sampled = sampled_per_dim[d]

        sampled_reg = sampled.copy()
        sampled_class = sampled.copy()
        sampled_class[d] = sampled_class[d].apply(map_rating)

        df_reg = build_rows(sampled_reg, transcripts, meta, d, participant_col)
        df_class = build_rows(sampled_class, transcripts, meta, d, participant_col)

        data_reg = to_alpaca_list(df_reg, instruction_text, is_regression=True)
        data_class = to_alpaca_list(df_class, instruction_text, is_regression=False)

        if OUTPUT_MODE == "separate":
            out_dir = OUT_BASE / spec["out_subdir"] / rater / safe_name(d)
            n_str = str(len(sampled))

            reg_path = out_dir / f"train_data_{SELECT_DATASET}_{rater}_reg_{safe_name(d)}_{n_str}.json"
            class_path = out_dir / f"train_data_{SELECT_DATASET}_{rater}_class_{safe_name(d)}_{n_str}.json"

            random.shuffle(data_reg)
            random.shuffle(data_class)
            write_json(reg_path, data_reg)
            write_json(class_path, data_class)

            print(f"[OK] Mode=separate Dataset={SELECT_DATASET} Rater={rater} Dimension={d} N={n_str}")
            print(f"     Regression:     {reg_path}")
            print(f"     Classification: {class_path}")

        else:
            all_reg.extend(data_reg)
            all_class.extend(data_class)

    # Combined output (one file for all selected dimensions)
    if OUTPUT_MODE == "combined":
        random.shuffle(all_reg)
        random.shuffle(all_class)

        n_str = str(len(shared_sample))
        dims_token = "ALL" if SELECT_DIMENSION.strip().lower() == "all" else safe_name("_".join(dims_to_run))

        out_dir = OUT_BASE / spec["out_subdir"] / rater / f"combined_{dims_token}"
        reg_path = out_dir / f"train_data_{SELECT_DATASET}_{rater}_reg_{dims_token}_{n_str}.json"
        class_path = out_dir / f"train_data_{SELECT_DATASET}_{rater}_class_{dims_token}_{n_str}.json"

        write_json(reg_path, all_reg)
        write_json(class_path, all_class)

        print(f"[OK] Mode=combined Dataset={SELECT_DATASET} Rater={rater} Dimensions={dims_to_run} N={n_str}")
        print(f"     Regression:     {reg_path}")
        print(f"     Classification: {class_path}")


if __name__ == "__main__":
    main()
