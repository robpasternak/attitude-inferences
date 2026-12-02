import argparse
import json
import random
from enum import Enum
from pathlib import Path

import pandas as pd

ADJ_TYPES_WANT_HOPE = ["size", "cost", "color", "nationality"]
PLURAL_NUMBERS = [
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
]


class DataGenType(Enum):
    WANT_HOPE = "want_hope"
    MONOTONICITY = "monotonicity"
    VERIDICALITY = "veridicality"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_type",
        type=str,
        required=True,
        choices=[e.value for e in DataGenType],
    )
    parser.add_argument("--num_items", type=int, default=1000)
    return parser.parse_args()


def add_article_to_np(np: str) -> str:
    if np.lower().startswith(("a", "e", "i", "o", "u")):
        return "an " + np
    return "a " + np


def construct_want_hope_dataset(
    seed_path: str | Path, output_csv_path: str | Path, num_items: int = 1000
):
    with Path(seed_path).open() as f:
        seed_data = json.load(f)
    data = pd.DataFrame(
        columns=["item", "prefix", "generation", "attitude", "condition"]
    )
    item_counter = 0
    while item_counter < num_items:
        name = random.choice(seed_data["names"])
        prepositions = list(seed_data["prepositions"].keys())
        preposition = random.choice(prepositions)
        noun_cat = random.choice(seed_data["prepositions"][preposition])
        noun = random.choice(list(seed_data["nouns"][noun_cat].keys()))
        two_adj_cats_indices = sorted(
            random.sample(range(len(seed_data["nouns"][noun_cat][noun])), 2)
        )
        two_adj_cats = [
            seed_data["nouns"][noun_cat][noun][i] for i in two_adj_cats_indices
        ]
        two_adjs = [random.choice(seed_data["adjectives"][cat]) for cat in two_adj_cats]
        one_adj = random.sample(two_adjs, 1)

        zero_adj_np = add_article_to_np(noun)
        one_adj_np = add_article_to_np(" ".join(one_adj + [noun]))
        two_adj_np = add_article_to_np(" ".join(two_adjs + [noun]))

        want_gen_sentence = f"I want {name} to be {preposition} {one_adj_np}."
        hope_gen_sentence = f"I hope that {name} is {preposition} {one_adj_np}."

        zero_adj_pos_prefix = f"{name} is {preposition} {zero_adj_np}, and "
        one_adj_pos_prefix = f"{name} is {preposition} {one_adj_np}, and "
        two_adj_pos_prefix = f"{name} is {preposition} {two_adj_np}, and "
        zero_adj_neg_prefix = f"{name} is not {preposition} {zero_adj_np}, and "
        one_adj_neg_prefix = f"{name} is not {preposition} {one_adj_np}, and "
        two_adj_neg_prefix = f"{name} is not {preposition} {two_adj_np}, and "

        if want_gen_sentence in data["generation"]:
            continue
        new_data = [
            [item_counter, zero_adj_pos_prefix, want_gen_sentence, "want", 0, "pos"],
            [item_counter, zero_adj_pos_prefix, hope_gen_sentence, "hope", 0, "pos"],
            [item_counter, one_adj_pos_prefix, want_gen_sentence, "want", 1, "pos"],
            [item_counter, one_adj_pos_prefix, hope_gen_sentence, "hope", 1, "pos"],
            [item_counter, two_adj_pos_prefix, want_gen_sentence, "want", 2, "pos"],
            [item_counter, two_adj_pos_prefix, hope_gen_sentence, "hope", 2, "pos"],
            [item_counter, zero_adj_neg_prefix, want_gen_sentence, "want", 0, "neg"],
            [item_counter, zero_adj_neg_prefix, hope_gen_sentence, "hope", 0, "neg"],
            [item_counter, one_adj_neg_prefix, want_gen_sentence, "want", 1, "neg"],
            [item_counter, one_adj_neg_prefix, hope_gen_sentence, "hope", 1, "neg"],
            [item_counter, two_adj_neg_prefix, want_gen_sentence, "want", 2, "neg"],
            [item_counter, two_adj_neg_prefix, hope_gen_sentence, "hope", 2, "neg"],
        ]

        data = pd.concat(
            [
                data,
                pd.DataFrame(
                    new_data,
                    columns=[
                        "item",
                        "prefix",
                        "generation",
                        "attitude",
                        "adj_count",
                        "polarity",
                    ],
                ),
            ],
            ignore_index=True,
        )
        item_counter += 1
    print(data.shape)
    data.to_csv(output_csv_path, index=False)


def construct_monotonicity_dataset(
    seed_path: str | Path, output_csv_path: str | Path, num_items: int = 2000
):
    with Path(seed_path).open() as f:
        seed_data = json.load(f)

    data = pd.DataFrame(
        columns=[
            "attitude",
            "entailment_type",
            "sentence_up",
            "sentence_down",
        ]
    )
    attitudes = list(seed_data["attitudes"].keys())
    item_counter = 0
    choices_so_far = []
    while item_counter < num_items:
        name = random.choice(list(seed_data["names"].keys()))
        name_full = seed_data["names"][name]["name"]
        name_pro = seed_data["names"][name]["pro_nom"]
        emb_verb = random.choice(list(seed_data["emb_verbs"].keys()))
        emb_verb_data = seed_data["emb_verbs"][emb_verb]
        emb_subj = random.choice(["I", "you", "we", "they"])
        emb_subj_acc = {"I": "me", "you": "you", "we": "us", "they": "them"}[emb_subj]
        obj_noun = random.choice(emb_verb_data["obj_noun"])
        obj_noun_data = seed_data["nouns"][obj_noun]
        adj_candidates = []
        for adj_cat in obj_noun_data["adj_cats"]:
            adj_candidates += seed_data["adjs"][adj_cat]
        adj = random.choice(adj_candidates)
        number = random.choice(PLURAL_NUMBERS)
        choices = [name, emb_verb, emb_subj, obj_noun, adj]
        if choices in choices_so_far:
            continue
        choices_so_far.append(choices)
        emb_verb_fin = emb_verb_data["fin"]["non_3s"]
        emb_verb_nonfin = emb_verb_data["nonfin"]
        obj_np_noadj = add_article_to_np(obj_noun_data["singular"])
        obj_np_sg = add_article_to_np(f"{adj} {obj_noun_data['singular']}")
        obj_np_pl = f"{number} {adj} {obj_noun_data['plural']}"
        emb_clause_fin_noadj = f"that {emb_subj} {emb_verb_fin} {obj_np_noadj}"
        emb_clause_fin_sg = f"that {emb_subj} {emb_verb_fin} {obj_np_sg}"
        emb_clause_fin_pl = f"that {emb_subj} {emb_verb_fin} {obj_np_pl}"
        emb_clause_nonfin_noadj = f"{emb_subj_acc} to {emb_verb_nonfin} {obj_np_noadj}"
        emb_clause_nonfin_sg = f"{emb_subj_acc} to {emb_verb_nonfin} {obj_np_sg}"
        emb_clause_nonfin_pl = f"{emb_subj_acc} to {emb_verb_nonfin} {obj_np_pl}"
        sub_data = []
        for attitude in attitudes:
            att_data = seed_data["attitudes"][attitude]
            att_form = att_data["3s"]
            emb_clause_noadj = (
                emb_clause_fin_noadj
                if att_data["clause_type"] == "fin"
                else emb_clause_nonfin_noadj
            )
            emb_clause_sg = (
                emb_clause_fin_sg
                if att_data["clause_type"] == "fin"
                else emb_clause_nonfin_sg
            )
            emb_clause_pl = (
                emb_clause_fin_pl
                if att_data["clause_type"] == "fin"
                else emb_clause_nonfin_pl
            )
            sentence_up_adj = f"{name_full} {att_form} {emb_clause_noadj}, but {name_pro} doesn't {attitude} {emb_clause_sg}."
            sentence_down_adj = f"{name_full} {att_form} {emb_clause_sg}, but {name_pro} doesn't {attitude} {emb_clause_noadj}."
            sentence_up_num = f"{name_full} {att_form} {emb_clause_sg}, but {name_pro} doesn't {attitude} {emb_clause_pl}."
            sentence_down_num = f"{name_full} {att_form} {emb_clause_pl}, but {name_pro} doesn't {attitude} {emb_clause_sg}."
            sub_data += [
                [attitude, "adj", sentence_up_adj, sentence_down_adj],
                [attitude, "num", sentence_up_num, sentence_down_num],
            ]
        data = pd.concat([data, pd.DataFrame(columns = ["attitude",
                    "entailment_type",
                    "sentence_up",
                    "sentence_down"], data = sub_data)])
        item_counter += 1
    data.to_csv(output_csv_path, index=False)

def construct_veridicality_dataset(seed_path: Path, output_csv_path: Path, num_items: int | None = None):
    with Path(seed_path).open() as f:
        seed_data = json.load(f)

    data = pd.DataFrame(
        columns=[
            "attitude",
            "prefix",
            "generation"
        ]
    )
    attitudes = list(seed_data["attitudes"].keys())
    item_counter = 0
    choices_so_far = []
    while item_counter < num_items:
        name = seed_data["names"][random.choice(list(seed_data["names"].keys()))]["name"]
        emb_verb = seed_data["emb_verbs"][random.choice(list(seed_data["emb_verbs"].keys()))]
        emb_verb_form = emb_verb["form"]
        emb_subj = random.choice(["I", "you", "we", "they"])
        obj_noun = seed_data["nouns"][random.choice(emb_verb["obj_noun"])]
        adj_candidates = []
        for adj_cat in obj_noun["adj_cats"]:
            adj_candidates += seed_data["adjs"][adj_cat]
        adj = random.choice(adj_candidates)
        choices = [name, emb_verb, emb_subj, obj_noun, adj]
        if choices in choices_so_far:
            continue
        choices_so_far.append(choices)
        for attitude in attitudes:
            att_data = seed_data["attitudes"][attitude]
            att_form = att_data["past"]
            obj_np = add_article_to_np(f"{adj} {obj_noun['singular']}")
            prefix = f"{name} {att_form} that {emb_subj} {emb_verb_form} {obj_np},"
            gen = f" but {emb_subj} didn't."
            sub_data = [[attitude, prefix, gen]]
            data = pd.concat([data, pd.DataFrame(columns = ["attitude",
                        "prefix",
                        "generation"], data = sub_data)])
        item_counter += 1
    data.to_csv(output_csv_path, index=False)


def construct_dataset(dataset_type: DataGenType, num_items: int | None = None):
    if dataset_type == DataGenType.WANT_HOPE:
        construct_want_hope_dataset(
            seed_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "seed_data"
            / "want_hope.json",
            output_csv_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "data"
            / "want_hope.csv",
            num_items=num_items,
        )
    elif dataset_type == DataGenType.MONOTONICITY:
        construct_monotonicity_dataset(
            seed_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "seed_data"
            / "monotonicity.json",
            output_csv_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "data"
            / "monotonicity.csv",
            num_items=num_items,
        )
    elif dataset_type == DataGenType.VERIDICALITY:
        construct_veridicality_dataset(
            seed_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "seed_data"
            / "veridicality.json",
            output_csv_path=Path(__file__).parent.parent.parent
            / "datasets"
            / "data"
            / "veridicality.csv",
            num_items=num_items,
        )


if __name__ == "__main__":
    args = parse_args()
    construct_dataset(
        dataset_type=DataGenType(args.dataset_type), num_items=args.num_items
    )
