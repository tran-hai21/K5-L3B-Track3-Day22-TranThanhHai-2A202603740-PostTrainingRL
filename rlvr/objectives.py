"""Scalar exercises for grouped policy objectives."""

import math


def _finite_number(value, label):
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} phải là số hữu hạn.")
    return float(value)


def _sample_std(values):
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list.")
    if type(G) is not int or G <= 0:
        raise ValueError("G phải là int dương.")
    if scale not in {"group", "batch", "none"}:
        raise ValueError("scale phải là group, batch hoặc none.")
    eps_value = _finite_number(eps, "eps")
    if eps_value < 0:
        raise ValueError("eps không được âm.")
    values = [_finite_number(value, "reward") for value in rewards]
    if not values:
        return [], 0.0
    if len(values) % G:
        raise ValueError("Độ dài rewards phải là bội của G.")
    batch_std = _sample_std(values)
    advantages = []
    zero_std = 0
    groups = len(values) // G
    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        reference = group_std if scale in {"group", "none"} else batch_std
        if reference <= 1e-8:
            zero_std += 1
        if scale == "none":
            denominator = 1.0
        else:
            denominator = reference + eps_value
        for value in group:
            advantages.append(0.0 if denominator == 0 else (value - mean) / denominator)
    return advantages, zero_std / groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    ratio_value = _finite_number(ratio, "ratio")
    advantage = _finite_number(adv, "adv")
    low = _finite_number(eps_low, "eps_low")
    high = low if eps_high is None else _finite_number(eps_high, "eps_high")
    if ratio_value < 0 or low < 0 or high < 0:
        raise ValueError("ratio và epsilon phải không âm.")
    clipped = min(max(ratio_value, 1.0 - low), 1.0 + high)
    return -min(ratio_value * advantage, clipped * advantage)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list.")
    if len(per_token) != len(mask):
        raise ValueError("Hai list phải cùng số completion.")
    kept_rows = []
    for losses, flags in zip(per_token, mask, strict=True):
        if not isinstance(losses, list) or not isinstance(flags, list) or len(losses) != len(flags):
            raise ValueError("Mỗi hàng loss và mask phải cùng độ dài.")
        kept = []
        for loss, flag in zip(losses, flags, strict=True):
            value = _finite_number(loss, "token loss")
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError("mask chỉ chứa int 0 hoặc 1.")
            if flag:
                kept.append(value)
        kept_rows.append(kept)
    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        return sum(sum(row) / len(row) if row else 0.0 for row in kept_rows) / len(kept_rows)
    total = sum(sum(row) for row in kept_rows)
    count = sum(len(row) for row in kept_rows)
    return total / count if count else 0.0
