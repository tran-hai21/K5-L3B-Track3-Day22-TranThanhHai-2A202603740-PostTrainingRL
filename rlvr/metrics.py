"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _int(value, label):
    if type(value) is not int:
        raise ValueError(f"{label} phải là int.")
    return value


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    _int(n, "n"), _int(c, "c"), _int(k, "k")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    _int(iters, "iters"), _int(seed, "seed")
    if iters <= 0:
        raise ValueError("iters phải dương.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    deltas = {}
    for key in ids:
        if not isinstance(key, str) or not key:
            raise ValueError("ID phải là str khác rỗng.")
        for data, label in ((a, "a"), (b, "b")):
            value = data[key]
            if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{label} chỉ chứa số hữu hạn.")
        family = families[key]
        if not isinstance(family, str) or not family:
            raise ValueError("Tên họ phải là str khác rỗng.")
        deltas[key] = float(a[key]) - float(b[key])
    strata = {}
    for key in ids:
        strata.setdefault(families[key], []).append(key)
    ordered = [(family, sorted(strata[family])) for family in sorted(strata)]
    point = sum(deltas.values()) / len(deltas)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for _, keys in ordered:
            for _ in range(len(keys)):
                drawn.append(deltas[keys[rng.randrange(len(keys))]])
        means.append(sum(drawn) / len(drawn))
    means.sort()
    # p = 1/40 và 39/40; tính ceil bằng số nguyên để không lệch do sai số float.
    lo = means[(iters + 39) // 40 - 1]
    hi = means[(39 * iters + 39) // 40 - 1]
    return point, lo, hi


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy khác rỗng.")
    ks = []
    for k in k_list:
        _int(k, "k")
        if k <= 0:
            raise ValueError("k phải dương.")
        ks.append(k)
    if len(set(ks)) != len(ks):
        raise ValueError("k_list phải duy nhất.")
    if not rows:
        return {}
    grouped = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        if type(row.get("sample_idx")) is not int or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(row.get("length")) is not int or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        for key in ("greedy", "formatted", "truncated"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"{key} phải là bool.")
        grouped.setdefault(row["checkpoint"], []).append(row)

    def tasks_of(subset):
        """id -> (n mẫu thường, c đúng, dòng greedy, họ); kiểm schema và ID."""
        tasks = {}
        for row in subset:
            tasks.setdefault(row["id"], []).append(row)
        resolved = {}
        for task_id, task_rows in tasks.items():
            families = {row["family"] for row in task_rows}
            if len(families) != 1:
                raise ValueError(f"ID {task_id} thuộc nhiều họ.")
            sampled = [row for row in task_rows if not row["greedy"]]
            greedy = [row for row in task_rows if row["greedy"]]
            if not sampled or len(greedy) != 1:
                raise ValueError(f"Cần mẫu thường và đúng một greedy cho {task_id}.")
            if len({row["sample_idx"] for row in task_rows}) != len(task_rows):
                raise ValueError(f"sample_idx bị trùng cho {task_id}.")
            n = len(sampled)
            if any(k > n for k in ks):
                raise ValueError("k vượt số mẫu thường.")
            resolved[task_id] = (n, sum(row["correct"] for row in sampled), greedy[0],
                                 families.pop())
        return resolved

    def score(subset):
        resolved = tasks_of(subset)
        result = {f"pass_at_{k}": _mean([pass_at_k(n, c, k) for n, c, _, _ in resolved.values()])
                  for k in ks}
        result["greedy_accuracy"] = _mean([greedy["correct"] for _, _, greedy, _ in resolved.values()])
        result["format_rate"] = _mean([row["formatted"] for row in subset])
        result["truncation_rate"] = _mean([row["truncated"] for row in subset])
        result["mean_length"] = _mean([row["length"] for row in subset])
        by_family = {}
        for family in sorted({family for _, _, _, family in resolved.values()}):
            family_rows = [row for row in subset if row["family"] == family]
            family_tasks = [item for item in resolved.values() if item[3] == family]
            entry = {f"pass_at_{k}": _mean([pass_at_k(n, c, k) for n, c, _, _ in family_tasks])
                     for k in ks}
            entry["greedy_accuracy"] = _mean([greedy["correct"] for _, _, greedy, _ in family_tasks])
            entry["format_rate"] = _mean([row["formatted"] for row in family_rows])
            entry["truncation_rate"] = _mean([row["truncated"] for row in family_rows])
            entry["mean_length"] = _mean([row["length"] for row in family_rows])
            by_family[family] = entry
        result["by_family"] = by_family
        return result

    return {checkpoint: score(grouped[checkpoint]) for checkpoint in sorted(grouped)}
