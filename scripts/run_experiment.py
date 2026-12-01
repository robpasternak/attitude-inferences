import argparse
import json
from enum import Enum
from pathlib import Path

import pandas as pd

from att_presup.lm.hf_lm import HFLM

with (Path(__file__).parent / "models.json").open() as f:
    MODEL_INFO = json.load(f)

EVAL_DATA_PATHS = {
    "want_hope": Path(__file__).parent.parent / "datasets" / "data" / "want_hope.csv",
    "monotonicity": Path(__file__).parent.parent
    / "datasets"
    / "data"
    / "monotonicity.csv",
    "veridicality": Path(__file__).parent.parent
    / "datasets"
    / "data"
    / "veridicality.csv",
}

SAVE_FOLDER_PATHS = {
    "want_hope": Path(__file__).parent.parent / "results" / "want_hope",
    "monotonicity": Path(__file__).parent.parent / "results" / "monotonicity",
    "veridicality": Path(__file__).parent.parent / "results" / "veridicality",
}

DATA_COL_PAIRS = {
    "want_hope": [("prefix", "generation")],
    "monotonicity": [(None, "sentence_up"), (None, "sentence_down")],
    "veridicality": [("prefix", "generation")],
}


class EXPERIMENTS(str, Enum):
    WANT_HOPE = "want_hope"
    MONOTONICITY = "monotonicity"
    VERIDICALITY = "veridicality"


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments.

    --model <str>: Model key from scripts.models.json
    --quantize: Flag to 8-bit quantize the model (default: False)
    --device <str>: Device to run the model on (default: auto)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, help="Model key from scripts/models.json"
    )
    parser.add_argument(
        "--quantize",
        action=argparse.BooleanOptionalAction,
        help="Flag to 8-bit quantize the model (default: False)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run the model on (default: auto)",
    )
    parser.add_argument(
        "--dataset",
        type=EXPERIMENTS,
        default=EXPERIMENTS.MONOTONICITY,
        help="Dataset to use (default: monotonicity)",
    )
    return parser.parse_args()


def fix_na(cell_data):
    return "" if pd.isna(cell_data) else cell_data


def get_instruct_prefix(prefix: str, model: HFLM):
    chat_history = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": ""},
    ]
    if prefix:
        chat_history.append({"role": "assistant", "content": prefix})
    return model.make_prob_prompt_instruct(chat_history)


def run_lm(
    data: pd.DataFrame,
    data_col_pairs: list[tuple[str | None, str]],
    model: HFLM,
):

    for index, (prefix_col, gen_col) in enumerate(data_col_pairs):
        sum_col = (
            f"{prefix_col}_{gen_col}_sum_logprobs"
            if prefix_col is not None
            else f"{gen_col}_sum_logprobs"
        )
        mean_col = (
            f"{prefix_col}_{gen_col}_mean_logprobs"
            if prefix_col is not None
            else f"{gen_col}_mean_logprobs"
        )
        prefixes = (
            [fix_na(prefix) for prefix in data[prefix_col].to_list()]
            if prefix_col is not None
            else [""] * len(data)
        )
        if model.instruct:
            prefixes = [get_instruct_prefix(prefix, model) for prefix in prefixes]
            instruct_prefix_colname = (
                f"{prefix_col}_instruct_prefix"
                if prefix_col is not None
                else "noprefix_instruct_prefix"
            )
            if instruct_prefix_colname not in data.columns:
                data[instruct_prefix_colname] = prefixes
        generations = [fix_na(gen) for gen in data[gen_col].to_list()]
        description = (
            f"Col {index + 1}/{len(data_col_pairs)}. Pre: {prefix_col}. Gen: {gen_col}."
        )
        logprobs = model.get_sum_and_mean_logprobs(
            prefixes=prefixes, generations=generations, description=description
        )
        data[sum_col] = [results[0] for results in logprobs]
        data[mean_col] = [results[1] for results in logprobs]


def run_experiment(
    dataset: str,
    model_name: str,
    quantize: bool = False,
    device: str = "auto",
    checkpoints: int = 1000,
):
    data_path = EVAL_DATA_PATHS[dataset]
    data_col_pairs = DATA_COL_PAIRS[dataset]
    data = pd.read_csv(data_path)

    save_folder = SAVE_FOLDER_PATHS[dataset]
    save_folder.mkdir(parents=True, exist_ok=True)
    save_path = save_folder / f"{model_name}.csv"
    already_done = pd.read_csv(save_path) if save_path.exists() else pd.DataFrame()
    print(f"Already done rows: {len(already_done)}")
    not_done_yet = len(data) - len(already_done)
    print(f"Rows remaining: {not_done_yet}")
    total_batches = (len(data) - len(already_done)) // checkpoints + (
        1 if (len(data) - len(already_done)) % checkpoints != 0 else 0
    )
    print(f"Batches remaining: {total_batches}")

    model_info = MODEL_INFO[model_name]
    model = HFLM(
        model_name=model_info["model_name"],
        quantize=model_info.get("quantize", False) or quantize,
        device=device,
        instruct=model_info.get("model_kwargs", {}).get("instruct", False),
        is_thinking_model=model_info.get("model_kwargs", {}).get(
            "is_thinking_model", False
        ),
    )
    for batch_num, start_index in enumerate(
        range(len(already_done), len(data), checkpoints)
    ):
        end_index = start_index + checkpoints
        current_batch = batch_num + 1
        chunk = data.iloc[start_index:end_index]
        print(f"Running model {model_name}, batch {current_batch}/{total_batches}")
        run_lm(
            data=chunk,
            data_col_pairs=data_col_pairs,
            model=model,
        )
        already_done = pd.concat([already_done, chunk], ignore_index=True)
        already_done.to_csv(save_path, index=False)

    already_done.to_csv(save_path, index=False)


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        dataset=args.dataset,
        model_name=args.model,
        quantize=args.quantize,
        device=args.device,
    )
