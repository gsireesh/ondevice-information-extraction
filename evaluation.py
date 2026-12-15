import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from dataclasses import asdict
    from seqeval.metrics import f1_score, precision_score, recall_score, classification_report
    from seqeval.scheme import IOB2

    from datatypes import PredictionResult, EvalMetric
    from data import load_data
    from prediction import prediction

    def compute_metric(y_true: list[list[str]], result: PredictionResult, strict: bool = False) -> EvalMetric:
        if strict:
            return EvalMetric(
            f1=f1_score(y_true, result.y_pred, mode="strict", scheme=IOB2),
            precision=precision_score(y_true, result.y_pred, mode="strict", scheme=IOB2),
            recall=recall_score(y_true, result.y_pred, mode="strict", scheme=IOB2)
        )
        return EvalMetric(
            f1=f1_score(y_true, result.y_pred),
            precision=precision_score(y_true, result.y_pred),
            recall=recall_score(y_true, result.y_pred)
        )

    def evaluate(model_name: str, dataset_name: str, split: str, subset: str | None, filter_invalid_tags: bool = False) -> tuple[EvalMetric, EvalMetric]: 
        data = load_data(dataset_name, subset=subset, split=split)
        pred_result = prediction(data, model=model_name, filter_invalid_tags=filter_invalid_tags)
        #breakpoint()
        default_metric = compute_metric(data.true_tags, pred_result, strict=False)
        strict_metric = compute_metric(data.true_tags, pred_result, strict=True)
        print(classification_report(data.true_tags, pred_result.y_pred))
        print(classification_report(data.true_tags, pred_result.y_pred, mode='strict', scheme=IOB2))

        return default_metric, strict_metric

    if __name__ == "__main__":
        models = ["dspy", "llm"]
        subsets = ["conll2003"]

        for subset in subsets:
            for model in models:
                default_m, strict_m = evaluate(model, "DFKI-SLT/cross_ner", split="test[:100]", subset=subset, filter_invalid_tags=False)
                print(f"{subset} | {model} | default F1: {default_m.f1} | strict F1: {strict_m.f1}")
    return


if __name__ == "__main__":
    app.run()
