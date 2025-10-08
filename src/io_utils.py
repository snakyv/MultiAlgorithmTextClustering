from pathlib import Path
from typing import List, Tuple

def load_documents(data_dir: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Читає всі .txt у вкладених теках data_dir/<class>/*.txt
    Повертає тексти, істинні мітки (імена підпапок), та імена файлів.
    """
    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Data dir not found: {data_dir}")

    texts, labels, filenames = [], [], []
    for cls_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
        cls = cls_dir.name
        for txt in sorted(cls_dir.glob("*.txt")):
            text = txt.read_text(encoding="utf-8", errors="ignore")
            # Невеличке прибирання керуючих символів
            text = text.replace("\x00", " ")
            texts.append(text)
            labels.append(cls)
            filenames.append(str(txt.relative_to(base)))
    if not texts:
        raise RuntimeError("Не знайдено жодного .txt у підтеках data_dir.")
    return texts, labels, filenames
