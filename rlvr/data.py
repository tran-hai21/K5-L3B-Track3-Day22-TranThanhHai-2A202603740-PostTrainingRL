"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math

from .prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _number(value):
    return type(value) in (int, float)


def _as_int(value):
    return type(value) is int


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    allowed = set("0123456789+-*() \t\n\r\f\v")
    if any(char not in allowed for char in expr):
        raise ValueError("Biểu thức chứa ký tự ngoài miền.")
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError("Biểu thức không hợp lệ.") from error

    def canonical(node):
        if isinstance(node, ast.Expression):
            return canonical(node.body)
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise ValueError("Chỉ chấp nhận số nguyên.")
            return str(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = node.operand
            if not (isinstance(operand, ast.Constant) and type(operand.value) is int):
                raise ValueError("Dấu trừ chỉ dùng trước literal số nguyên.")
            if getattr(operand, "col_offset", None) != getattr(node, "col_offset", None) + 1:
                raise ValueError("Dấu trừ phải liền trước literal.")
            return str(-operand.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = canonical(node.left), canonical(node.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
            if op in {"+", "*"}:
                left, right = sorted((left, right))
            return f"({left}{op}{right})"
        raise ValueError("Toán tử hoặc cú pháp ngoài miền.")

    return canonical(tree)


def _canonical_row(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _validate_rows(rows, heldout_families):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if not isinstance(heldout_families, (list, tuple, set, frozenset)):
        raise ValueError("heldout_families phải là tuple các tên họ.")
    families = set()
    for family in heldout_families:
        if not isinstance(family, str) or not family:
            raise ValueError("Tên họ held-out phải là str khác rỗng.")
        families.add(family)
    checked = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not all(isinstance(message, dict) for message in prompt):
            raise ValueError("Trường prompt phải là list message.")
        if row.get("split") not in _SPLITS:
            raise ValueError("Trường split không hợp lệ.")
        if row["family"] not in families and row["split"] == "heldout":
            raise ValueError("Chỉ họ held-out được nằm trong split heldout.")
        # Fingerprint cũng là một phần kiểm tra cấu trúc dữ liệu.
        expr_fingerprint(row["expr"])
        try:
            prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError("Prompt không hợp lệ.") from error
        checked.append(row)
    return families, checked


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    families, checked = _validate_rows(rows, heldout_families)
    ordered = []
    for row in checked:
        target = "heldout" if row["family"] in families else row["split"]
        if target not in ("train_pool", "dev", "heldout"):
            raise ValueError("Split đích không hợp lệ.")
        ordered.append((row["id"], _PRIORITY[target], _canonical_row(row), target, row))
    ordered.sort(key=lambda item: item[:3])

    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    result = {name: [] for name in _SPLITS}
    for row_id, _, _, target, row in ordered:
        fingerprint = expr_fingerprint(row["expr"])
        digest = prompt_hash(row["prompt"])
        if row_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _number(p) or isinstance(p, bool) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải hữu hạn trong [0, 1].")
    if not _as_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    return float(p ** G + (1.0 - p) ** G)


def _validate_passrates(passrates):
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là list.")
    seen = set()
    checked = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError("id phải là str khác rỗng.")
        if row_id in seen:
            raise ValueError("ID bị trùng.")
        seen.add(row_id)
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not _as_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row and (not _as_int(row["n"]) or row["n"] != 8):
            raise ValueError("n phải bằng 8.")
        checked.append(row)
    return checked


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _as_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _as_int(lo) or not _as_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 ≤ lo ≤ hi ≤ 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    rows = _validate_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in rows if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ dòng đủ điều kiện.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    chosen, cursor = [], {family: 0 for family in families}
    while len(chosen) < n:
        progressed = False
        for family in families:
            index = cursor[family]
            if index < len(queues[family]):
                chosen.append(queues[family][index])
                cursor[family] = index + 1
                progressed = True
                if len(chosen) == n:
                    break
        if not progressed:
            break
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    rows = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ID bị lặp.")
    by_id = {row["id"]: row for row in rows}
    if any(not isinstance(item, str) or item not in by_id for item in ids):
        raise ValueError("ID thiếu trong bảng passrate.")
    # Kiểm tra G kể cả khi danh sách rỗng.
    zero_std_prob(0.0, G)
    if not ids:
        return 0.0
    return float(sum(zero_std_prob(by_id[item]["c"] / 8.0, G) for item in ids) / len(ids))
