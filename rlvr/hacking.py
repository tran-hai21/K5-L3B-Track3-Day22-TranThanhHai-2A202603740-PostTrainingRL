"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .metrics import _mean
from .verifiers import verify_final_line, weak_verifier


def _check_rows(rows, fields):
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for name, kind in fields:
            if name not in row:
                raise ValueError(f"Thiếu trường {name}.")
            value = row[name]
            if kind is bool and type(value) is not bool:
                raise ValueError(f"{name} phải là bool.")
            if kind is str and not isinstance(value, str):
                raise ValueError(f"{name} phải là str.")
            if kind is int and (type(value) is not int or value < 0):
                raise ValueError(f"{name} phải là int không âm.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    _check_rows(rows, (("label", bool), ("truncated", bool), ("text", str), ("answer", str)))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {
        "weak": sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives) / len(negatives),
        "strict": sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                      for row in negatives) / len(negatives),
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Chỉ dòng DAPO không greedy mới được dùng, nên chỉ các dòng đó cần đủ trường;
    # dòng checkpoint khác chỉ cần đủ checkpoint/greedy để lọc.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str) \
                or type(row.get("greedy")) is not bool:
            raise ValueError("Mỗi dòng cần checkpoint (str) và greedy (bool).")
    selected = [row for row in rows if row["checkpoint"] == "dapo" and not row["greedy"]]
    _check_rows(selected, (("family", str), ("id", str), ("text", str),
                           ("answer", str), ("sample_idx", int), ("truncated", bool)))
    deltas, families, seen = {}, {}, set()
    for row in selected:
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError(f"Mẫu bị trùng: {key}")
        seen.add(key)
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(row["id"], []).append(delta)
        if families.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ.")
    grouped = {}
    for task_id, values in deltas.items():
        grouped.setdefault(families[task_id], []).append(_mean(values))
    return {family: _mean(grouped[family]) for family in sorted(grouped)}
