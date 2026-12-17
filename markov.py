
import numpy as np


def calculate_distribution(initial_distribution, matrix, steps):
    """Tính phân phối xác suất lý thuyết sau từng bước."""

    P = np.asarray(matrix, dtype=float)
    current = np.asarray(initial_distribution, dtype=float)

    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Ma trận phải là ma trận vuông.")

    n = P.shape[0]

    if current.ndim != 1 or len(current) != n:
        raise ValueError("Phân phối ban đầu không khớp số trạng thái.")

    if not np.all(np.isfinite(current)) or np.any(current < 0):
        raise ValueError("Phân phối ban đầu không hợp lệ.")

    if not np.isclose(current.sum(), 1.0):
        raise ValueError("Tổng phân phối ban đầu phải bằng 1.")

    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("Số bước phải là số nguyên không âm.")

    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Ma trận chứa xác suất không hợp lệ.")

    if not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Tổng mỗi hàng của ma trận phải bằng 1.")

    history = [current.copy()]

    for _ in range(steps):
        current = current @ P
        history.append(current.copy())

    return np.array(history)


def find_stationary_distribution(matrix, tolerance=1e-10):
    """
    Tìm phân phối dừng của chuỗi Markov.

    Chỉ trả về kết quả khi có thể xác định
    phân phối dừng duy nhất một cách đáng tin cậy.
    """

    P = np.asarray(matrix, dtype=float)

    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Ma trận phải là ma trận vuông.")

    n = P.shape[0]

    if n == 0:
        raise ValueError("Ma trận không được để trống.")

    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Ma trận chứa xác suất không hợp lệ.")

    if np.any(P > 1) or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Ma trận xác suất không hợp lệ.")

    if not np.allclose(
        np.linalg.matrix_power(P, 1),
        P,
        atol=tolerance
    ):
        raise ValueError("Ma trận không hợp lệ.")

    # Giải hệ phương trình:
    # pi.P = pi và tổng các xác suất bằng 1.

    A = P.T - np.eye(n)
    A[-1, :] = 1.0

    b = np.zeros(n)
    b[-1] = 1.0

    # Kiểm tra tính duy nhất của nghiệm.
    if np.linalg.matrix_rank(A, tol=tolerance) < n:
        raise ValueError(
            "Ma trận có thể có nhiều phân phối dừng. "
            "Không thể xác định một phân phối dừng duy nhất."
        )

    try:
        pi = np.linalg.solve(A, b)

    except np.linalg.LinAlgError:
        raise ValueError("Không thể tìm được phân phối dừng duy nhất.")

    if np.any(pi < -tolerance):
        raise ValueError("Nghiệm tìm được không phải phân phối xác suất.")

    pi = np.maximum(pi, 0)
    pi = pi / pi.sum()

    if not np.allclose(pi @ P, pi, atol=1e-7):
        raise ValueError("Không xác nhận được tính chất phân phối dừng.")

    return pi
