
import numpy as np


def calculate_statistics(counts, states):
    """
    Tính thống kê số lần xuất hiện của từng trạng thái.
    """

    counts = np.asarray(counts)

    if counts.ndim != 1 or len(counts) != len(states):
        raise ValueError("Dữ liệu thống kê không khớp số trạng thái.")

    if np.any(counts < 0):
        raise ValueError("Số lần xuất hiện không được âm.")

    total = counts.sum()

    if total == 0:
        raise ValueError("Không có dữ liệu để thống kê.")

    percentages = counts / total * 100

    result = {}

    for i, state in enumerate(states):
        result[state] = {
            "count": int(counts[i]),
            "percentage": float(percentages[i])
        }

    most_common = states[int(np.argmax(counts))]

    return {
        "total": int(total),
        "details": result,
        "most_common": most_common
    }


def compare_distributions(theoretical, experimental, states):
    """
    So sánh phân phối lý thuyết và thực nghiệm.
    """

    theoretical = np.asarray(theoretical, dtype=float)
    experimental = np.asarray(experimental, dtype=float)

    if theoretical.ndim != 1 or experimental.ndim != 1:
        raise ValueError("Hai phân phối phải là vector một chiều.")

    if len(theoretical) != len(states):
        raise ValueError("Phân phối lý thuyết không khớp trạng thái.")

    if len(experimental) != len(states):
        raise ValueError("Phân phối thực nghiệm không khớp trạng thái.")

    differences = np.abs(theoretical - experimental)

    result = {}

    for i, state in enumerate(states):
        result[state] = {
            "theoretical": float(theoretical[i]),
            "experimental": float(experimental[i]),
            "error": float(differences[i] * 100)
        }

    return {
        "details": result,
        "max_error": float(np.max(differences) * 100),
        "mean_error": float(np.mean(differences) * 100)
    }


def convergence_analysis(frequencies):
    """
    Phân tích sự thay đổi tần suất theo số bước mô phỏng.
    """

    frequencies = np.asarray(frequencies, dtype=float)

    if frequencies.ndim != 2:
        raise ValueError("Dữ liệu tần suất phải là ma trận hai chiều.")

    if frequencies.shape[0] == 0:
        raise ValueError("Không có dữ liệu để phân tích.")

    return {
        "final_distribution": frequencies[-1].tolist(),
        "history": frequencies.tolist()
    }
