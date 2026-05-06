from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Iterable, List

from mace.cli.run_generator_only import _build_score_entries, _build_score_pairs, _load_existing_records_for_resume
from mace.schema import CaseSample
from mace.utils import expand_cli_path, parse_path_mappings, read_jsonl, remap_case_row_paths, write_json, write_jsonl


DEFAULT_MATRIX_LONG = {
    "abnormality_abnormality": 0.4276119164393705,
    "abnormality_anatomy": 0.6240929990607657,
    "abnormality_disease": 0.0034478181112993847,
    "abnormality_non-abnormality": 0.5431049700217344,
    "abnormality_non-disease": 0.27005425386213877,
    "anatomy_abnormality": 0.7487824274337533,
    "anatomy_anatomy": 0.2856134859160784,
    "anatomy_disease": 0.4592143222158069,
    "anatomy_non-abnormality": 0.02097055139911715,
    "anatomy_non-disease": 0.00013736314126696204,
    "disease_abnormality": 0.8396510075734789,
    "disease_anatomy": 0.9950209388542061,
    "disease_disease": 0.8460555030578727,
    "disease_non-abnormality": 0.9820689020512646,
    "disease_non-disease": 0.3789136708096537,
    "non-abnormality_abnormality": 0.16546764653692908,
    "non-abnormality_anatomy": 0.018670610691852826,
    "non-abnormality_disease": 0.719397354576018,
    "non-abnormality_non-abnormality": 0.0009357166071730684,
    "non-abnormality_non-disease": 0.0927333564267591,
    "non-disease_abnormality": 0.7759420231214385,
    "non-disease_anatomy": 0.1839139293714062,
    "non-disease_disease": 0.10073046076318157,
    "non-disease_non-abnormality": 0.03860183811876373,
    "non-disease_non-disease": 0.34065681486566446,
    "neg_weight": 0.8716553966489615,
}

DEFAULT_MATRIX_SHORT = {
    "abnormality_abnormality": 0.4070293318365468,
    "abnormality_anatomy": 0.6952639610605605,
    "abnormality_disease": 0.28342529466226446,
    "abnormality_non-abnormality": 0.9479148658006686,
    "abnormality_non-disease": 0.23875064111146294,
    "anatomy_abnormality": 0.5829759950441763,
    "anatomy_anatomy": 0.7709590751917746,
    "anatomy_disease": 0.0006059634829551632,
    "anatomy_non-abnormality": 0.794672584951181,
    "anatomy_non-disease": 0.27982942400798977,
    "disease_abnormality": 0.8840397619834857,
    "disease_anatomy": 0.9637659445696822,
    "disease_disease": 0.19018958438059513,
    "disease_non-abnormality": 0.6962283914800402,
    "disease_non-disease": 0.943727057946997,
    "non-abnormality_abnormality": 0.1712744286898638,
    "non-abnormality_anatomy": 0.4485149671497294,
    "non-abnormality_disease": 0.00045065329822896076,
    "non-abnormality_non-abnormality": 0.0007887930317199857,
    "non-abnormality_non-disease": 0.8555432840895761,
    "non-disease_abnormality": 0.9555801066212176,
    "non-disease_anatomy": 0.13122106162635216,
    "non-disease_disease": 0.6072996585919443,
    "non-disease_non-abnormality": 0.05650711141169969,
    "non-disease_non-disease": 0.3214769399791204,
    "neg_weight": 0.3611577852354489,
}

NER_LABELS = [
    "B-ABNORMALITY",
    "I-ABNORMALITY",
    "B-NON-ABNORMALITY",
    "I-NON-ABNORMALITY",
    "B-DISEASE",
    "I-DISEASE",
    "B-NON-DISEASE",
    "I-NON-DISEASE",
    "B-ANATOMY",
    "I-ANATOMY",
    "O",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Compute RaTEScore only using local RaTEScore weights.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument("--preds", required=True, help="Path to existing generator outputs (.jsonl or output dir).")
    p.add_argument("--output", required=True, help="Path to save RaTEScore-only score json.")
    p.add_argument("--details-output", default="", help="Optional JSONL path for per-sample RaTEScore details.")
    p.add_argument("--weights-root", default="", help="Root dir containing BioLORD-2023-C and RaTE-NER-Deberta.")
    p.add_argument("--ner-model", default="", help="Path to RaTE-NER-Deberta model dir.")
    p.add_argument("--eval-model", default="", help="Path to BioLORD-2023-C model dir.")
    p.add_argument("--affinity-matrix", default="long", help="long, short, or path to a custom matrix json.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu", action="store_true", help="Force CPU instead of CUDA.")
    p.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="Optional path remap like /data/project=/workspace/project",
    )
    return p.parse_args()


def _resolve_model_paths(args: argparse.Namespace) -> tuple[str, str]:
    weights_root = str(args.weights_root or "").strip()
    ner_model = str(args.ner_model or "").strip()
    eval_model = str(args.eval_model or "").strip()
    if weights_root:
        root = Path(expand_cli_path(weights_root))
        if not ner_model:
            ner_model = str(root / "RaTE-NER-Deberta")
        if not eval_model:
            eval_model = str(root / "BioLORD-2023-C")
    if not ner_model or not eval_model:
        raise ValueError("Provide --weights-root or both --ner-model and --eval-model.")
    return expand_cli_path(ner_model), expand_cli_path(eval_model)


def _resolve_affinity_matrix(raw: str) -> dict[tuple[str, str], float]:
    value = str(raw or "long").strip()
    if value.lower() == "long":
        matrix_path = DEFAULT_MATRIX_LONG
    elif value.lower() == "short":
        matrix_path = DEFAULT_MATRIX_SHORT
    else:
        import json

        matrix_path = json.loads(Path(expand_cli_path(value)).read_text(encoding="utf-8"))
    return {(k.split("_")[0].upper(), k.split("_")[1].upper()): float(v) for k, v in matrix_path.items()}


def _sentence_split(texts: List[str]) -> tuple[List[str], List[bool]]:
    try:
        import medspacy

        nlp = medspacy.load(medspacy_enable=["medspacy_pyrush", "medspacy_context"])
        clean_text_list: List[str] = []
        is_start_list: List[bool] = []
        for text in texts:
            doc = nlp(text or "")
            is_start = True
            for sent in doc.sents:
                chunk = str(sent).strip()
                if len(chunk.split()) == 0 or len(chunk) < 3:
                    continue
                clean_text_list.append(chunk)
                is_start_list.append(is_start)
                is_start = False
        return clean_text_list, is_start_list
    except Exception:
        clean_text_list = []
        is_start_list = []
        splitter = re.compile(r"(?<=[.!?])\s+")
        for text in texts:
            parts = [x.strip() for x in splitter.split(str(text or "").strip()) if x.strip()]
            if not parts:
                parts = [str(text or "").strip()]
            for idx, part in enumerate(parts):
                if len(part) < 3:
                    continue
                clean_text_list.append(part)
                is_start_list.append(idx == 0)
        return clean_text_list, is_start_list


def _post_process(tokenized_text: List[str], predicted_entities: List[str], tokenizer: Any) -> List[tuple[str, str]]:
    entity_spans = []
    start = end = None
    entity_type = None
    for i, (token, label) in enumerate(zip(tokenized_text, predicted_entities[: len(tokenized_text)])):
        if token in ["[CLS]", "[SEP]"]:
            continue
        if label != "O" and i < len(predicted_entities) - 1:
            next_label = predicted_entities[i + 1]
            if label.startswith("B-") and next_label.startswith("I-"):
                start = i
                entity_type = label[2:]
            elif label.startswith("B-") and next_label.startswith("B-"):
                start = i
                end = i
                entity_spans.append((start, end, label[2:]))
                start = i
                entity_type = label[2:]
            elif label.startswith("B-") and next_label.startswith("O"):
                start = i
                end = i
                entity_spans.append((start, end, label[2:]))
                start = end = None
                entity_type = None
            elif label.startswith("I-") and next_label.startswith("B-"):
                end = i
                if start is not None:
                    entity_spans.append((start, end, entity_type))
                start = i
                entity_type = label[2:]
            elif label.startswith("I-") and next_label.startswith("O"):
                end = i
                if start is not None:
                    entity_spans.append((start, end, entity_type))
                start = end = None
                entity_type = None
    if start is not None and end is None:
        end = len(tokenized_text) - 2
        entity_spans.append((start, end, entity_type))
    save_pair = []
    for start, end, entity_type in entity_spans:
        entity_str = tokenizer.convert_tokens_to_string(tokenized_text[start : end + 1])
        save_pair.append((entity_str, entity_type))
    return save_pair


def _run_ner(texts: List[str], idx2label: dict[int, str], tokenizer: Any, model: Any, device: Any, batch_size: int):
    clean_text_list, is_start_list = _sentence_split(texts)
    predicted_labels = []

    for i in range(0, len(clean_text_list), batch_size):
        batch_text = clean_text_list[i : i + batch_size]
        inputs = tokenizer(
            batch_text,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with _torch().no_grad():
            outputs = model(**inputs)
        predicted_labels.extend(_torch().argmax(outputs.logits, dim=2).tolist())

    inputs = tokenizer(
        clean_text_list,
        max_length=512,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    save_pairs = []
    pad_token_id = tokenizer.pad_token_id

    for i, is_start in enumerate(is_start_list):
        predicted_entities = [idx2label[int(label)] for label in predicted_labels[i]]
        non_pad_mask = inputs["input_ids"][i] != pad_token_id
        non_pad_length = non_pad_mask.sum().item()
        non_pad_input_ids = inputs["input_ids"][i][:non_pad_length]
        tokenized_text = tokenizer.convert_ids_to_tokens(non_pad_input_ids)
        save_pair = _post_process(tokenized_text, predicted_entities, tokenizer)
        if is_start:
            save_pairs.append(save_pair)
        else:
            if save_pairs:
                save_pairs[-1].extend(save_pair)
            else:
                save_pairs.append(save_pair)
    return save_pairs


def _process_embedding(pair: List[tuple[str, str]], eval_tokenizer: Any, eval_model: Any, device: Any):
    entities = [item[0] for item in pair]
    types = [item[1] for item in pair]
    torch = _torch()
    if len(entities) == 0:
        embeds_word = torch.tensor([])
    else:
        with torch.no_grad():
            encoded = eval_tokenizer(
                entities,
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=30,
            ).to(device)
            embeds_word = eval_model(**encoded).last_hidden_state[:, 0, :].detach().cpu()
    return embeds_word, types


def _topk_similarity(embeddings1: Any, embeddings2: Any, k: int = 1):
    torch = _torch()
    F = _torch_functional()
    embeddings1 = F.normalize(embeddings1, p=2, dim=1)
    embeddings2 = F.normalize(embeddings2, p=2, dim=1)
    topk_values = []
    topk_indices = []
    for emb1 in embeddings1:
        similarities = torch.matmul(embeddings2, emb1)
        values, indices = torch.topk(similarities, k, largest=True)
        topk_values.append(values[0])
        topk_indices.append(indices[0])
    return topk_indices, topk_values


def _compute_rate(gt_embeds_word: Any, pred_embeds_word: Any, gt_types: List[str], pred_types: List[str], weight_matrix: dict[tuple[str, str], float]) -> float:
    neg_class = [
        ("NON-DISEASE", "DISEASE"),
        ("NON-ABNORMALITY", "ABNORMALITY"),
        ("DISEASE", "NON-DISEASE"),
        ("ABNORMALITY", "NON-ABNORMALITY"),
        ("NON-DISEASE", "ABNORMALITY"),
        ("NON-ABNORMALITY", "DISEASE"),
        ("DISEASE", "NON-ABNORMALITY"),
        ("ABNORMALITY", "NON-DISEASE"),
    ]
    neg_weight = float(weight_matrix[("NEG", "WEIGHT")])
    topk_indices, topk_values = _topk_similarity(gt_embeds_word, pred_embeds_word, k=1)
    topk_indices = [int(idx.cpu().numpy().tolist()) for idx in topk_indices]
    topk_values = [float(val.cpu().numpy().tolist()) for val in topk_values]
    topk_map = [pred_types[i] for i in topk_indices]
    weight_score = [float(weight_matrix[(gt_type, pred_type)]) for gt_type, pred_type in zip(gt_types, topk_map)]
    type_score = [neg_weight if (gt_type, pred_type) in neg_class else 1.0 for gt_type, pred_type in zip(gt_types, topk_map)]
    weighted_avg_score = 0.0
    weighted_sum = 0.0
    for score, weight, type_score_item in zip(topk_values, weight_score, type_score):
        weighted_avg_score += float(score) * float(weight) * float(type_score_item)
        weighted_sum += float(weight)
    return float(weighted_avg_score / weighted_sum) if weighted_sum != 0 else 0.0


def _compute_pair_scores(candidate_list: List[str], reference_list: List[str], scorer: "_RaTEScorer") -> tuple[List[float], List[dict[str, Any]]]:
    gt_pairs = _run_ner(reference_list, scorer.idx2label, scorer.ner_tokenizer, scorer.ner_model, scorer.device, scorer.batch_size)
    pred_pairs = _run_ner(candidate_list, scorer.idx2label, scorer.ner_tokenizer, scorer.ner_model, scorer.device, scorer.batch_size)
    rate_scores: List[float] = []
    details: List[dict[str, Any]] = []
    for cand, ref, gt_pair, pred_pair in zip(candidate_list, reference_list, gt_pairs, pred_pairs):
        gt_embeds_word, gt_types = _process_embedding(gt_pair, scorer.eval_tokenizer, scorer.eval_model, scorer.device)
        pred_embeds_word, pred_types = _process_embedding(pred_pair, scorer.eval_tokenizer, scorer.eval_model, scorer.device)
        if len(gt_embeds_word) == 0 or len(pred_embeds_word) == 0:
            score = 0.5
        else:
            precision_score = _compute_rate(gt_embeds_word, pred_embeds_word, gt_types, pred_types, scorer.affinity_matrix)
            recall_score = _compute_rate(pred_embeds_word, gt_embeds_word, pred_types, gt_types, scorer.affinity_matrix)
            score = 0.0 if precision_score + recall_score == 0 else float(2 * precision_score * recall_score / (precision_score + recall_score))
        rate_scores.append(score)
        details.append(
            {
                "candidate": cand,
                "reference": ref,
                "candidate_entities": [{"text": text, "type": typ} for text, typ in pred_pair],
                "reference_entities": [{"text": text, "type": typ} for text, typ in gt_pair],
                "rate_score": score,
            }
        )
    return rate_scores, details


def _torch():
    import torch

    return torch


def _torch_functional():
    import torch.nn.functional as F

    return F


class _RaTEScorer:
    def __init__(self, args: argparse.Namespace) -> None:
        torch = _torch()
        from transformers import AutoConfig, AutoModel, AutoModelForTokenClassification, AutoTokenizer

        ner_model_path, eval_model_path = _resolve_model_paths(args)
        use_gpu = not bool(args.cpu) and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_gpu else "cpu")
        self.batch_size = max(1, int(args.batch_size))
        self.affinity_matrix = _resolve_affinity_matrix(args.affinity_matrix)
        self.ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_path)
        self.ner_model = AutoModelForTokenClassification.from_pretrained(ner_model_path).eval().to(self.device)
        self.eval_tokenizer = AutoTokenizer.from_pretrained(eval_model_path)
        self.eval_model = AutoModel.from_pretrained(eval_model_path).eval().to(self.device)
        config = AutoConfig.from_pretrained(ner_model_path)
        self.idx2label = {int(k): v for k, v in dict(config.id2label or {i: label for i, label in enumerate(NER_LABELS)}).items()}


def main() -> None:
    args = parse_args()
    case_rows = read_jsonl(Path(expand_cli_path(args.cases)))
    path_mappings = parse_path_mappings(list(args.path_map or []))
    if path_mappings:
        case_rows = [remap_case_row_paths(r, path_mappings) for r in case_rows]
    if not case_rows:
        raise ValueError(f"No cases found: {args.cases}")

    preds_path = Path(expand_cli_path(args.preds))
    records = _load_existing_records_for_resume(preds_path)
    if not records:
        raise ValueError(f"No prediction records found: {preds_path}")

    samples = [CaseSample.from_dict(r) for r in case_rows]
    entries = _build_score_entries(samples, records)
    refs, hyps = _build_score_pairs(samples, records)
    if not refs or not hyps or not entries:
        raise ValueError("No aligned (reference, prediction) pairs found for RaTEScore.")

    scorer = _RaTEScorer(args)
    scores, details = _compute_pair_scores(hyps, refs, scorer)
    mean_score = float(sum(scores) / len(scores)) if scores else 0.0

    out = Path(expand_cli_path(args.output))
    payload = {
        "backend": "mace_ratescore_only",
        "success": True,
        "num_samples": len(scores),
        "metrics": {
            "RaTEScore": mean_score,
        },
        "preds": str(preds_path),
        "cases": str(args.cases),
        "weights": {
            "ner_model": _resolve_model_paths(args)[0],
            "eval_model": _resolve_model_paths(args)[1],
            "affinity_matrix": str(args.affinity_matrix),
        },
        "device": str(scorer.device),
    }
    write_json(out, payload)

    details_output = str(args.details_output or "").strip()
    if details_output:
        rows = []
        for entry, detail, score in zip(entries, details, scores):
            row = {
                "case_id": entry.get("case_id", ""),
                "rate_score": score,
                **detail,
            }
            rows.append(row)
        write_jsonl(Path(expand_cli_path(details_output)), rows)
        print(f"[score-ratescore-only][details-saved] {expand_cli_path(details_output)}")

    print(f"[score-ratescore-only] n={len(scores)} RaTEScore={mean_score:.4f}")
    print(f"[score-ratescore-only][saved] {out}")


if __name__ == "__main__":
    main()


