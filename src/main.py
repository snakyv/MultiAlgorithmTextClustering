import argparse
from pathlib import Path
import json
from pprint import pprint

from io_utils import load_documents
from text_pipeline import vectorize_texts
from clustering import get_algorithms
from evaluation import external_scores, internal_scores, dump_report_csv


def main(data_dir: str, out_dir: str, k: int):
    texts, y_true, filenames = load_documents(data_dir)
    X, vec = vectorize_texts(texts)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # Збережемо словник термів (корисно для протоколу)
    vocab_path = Path(out_dir) / "vocabulary.json"
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump(vec.get_feature_names_out().tolist(), f, ensure_ascii=False, indent=2)

    algos = get_algorithms(k=k)
    summary = {}

    for name, run in algos.items():
        print(f"\n=== {name.upper()} ===")
        labels = run(X)

        # Внутрішні метрики
        inner = internal_scores(X, labels)
        pprint({"internal": inner})

        # Зовнішні метрики (після Hungarian-відображення кластерів у класи)
        ext = external_scores(y_true, labels)
        mapped = ext["mapping"]
        report = ext["report"]
        conf = ext["confusion_matrix"]

        # Збереження CSV з призначеннями
        dump_report_csv(out_dir, name, filenames, y_true, labels, mapped)

        # Підготовка mapping у формат, безпечний для JSON
        mapping_json = {str(int(k)) if hasattr(k, "__int__") else str(k): str(v)
                        for k, v in mapped.items()}

        # Збереження JSON-звіту
        out_json = Path(out_dir) / f"{name}_report.json"
        with out_json.open("w", encoding="utf-8") as f:
            json.dump({
                "mapping": mapping_json,
                "classification_report": report,
                "internal_scores": inner,
                "confusion_matrix": conf.tolist()
            }, f, ensure_ascii=False, indent=2)

        # Консолі — короткий підсумок (macro avg)
        macro = report.get("macro avg", {})
        micro_f1 = report.get("accuracy", 0.0)  # у класиф. звіті accuracy = micro-F1 для збалансованого
        print(f"Mapping: {mapping_json}")
        print(f"Macro Precision={macro.get('precision', 0):.3f} "
              f"Recall={macro.get('recall', 0):.3f} "
              f"F1={macro.get('f1-score', 0):.3f} | Micro(F1≈acc)={micro_f1:.3f}")

        summary[name] = {
            "mapping": mapping_json,
            "internal": {k: float(v) for k, v in inner.items()},
            "macro": {
                "precision": float(macro.get("precision", 0)),
                "recall": float(macro.get("recall", 0)),
                "f1": float(macro.get("f1-score", 0)),
            },
            "micro_f1_approx": float(micro_f1)
        }

    # Підсумковий файл
    with (Path(out_dir) / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nГотово. Результати в: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document clustering (3 algorithms) with evaluation.")
    parser.add_argument("--data_dir", type=str, required=True, help="Папка з підпапками-класами і .txt файлами")
    parser.add_argument("--out_dir", type=str, default="./out", help="Куди зберігати результати")
    parser.add_argument("--k", type=int, required=True, help="Кількість кластерів (зазвичай = кількості підпапок-класів)")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, args.k)
