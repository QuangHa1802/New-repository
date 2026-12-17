
import numpy as np


def validate_matrix(matrix):
    """Kiểm tra ma trận xác suất chuyển trạng thái."""

    try:
        P = np.asarray(matrix, dtype=float)

    except (ValueError, TypeError):
        return False, "Ma trận chứa dữ liệu không phải số."

    if P.ndim != 2:
        return False, "Ma trận phải có hai chiều."

    if P.shape[0] == 0:
        return False, "Ma trận không được để trống."

    if P.shape[0] != P.shape[1]:
        return False, "Số hàng và số cột của ma trận phải bằng nhau."

    if not np.all(np.isfinite(P)):
        return False, "Ma trận không được chứa giá trị NaN hoặc vô cực."

    if np.any(P < 0) or np.any(P > 1):
        return False, "Mỗi xác suất phải nằm trong khoảng từ 0 đến 1."

    row_sums = np.sum(P, axis=1)

    if not np.allclose(row_sums, 1.0, atol=1e-8):
        return False, "Tổng xác suất của mỗi hàng phải bằng 1."

    return True, "Ma trận xác suất hợp lệ."


def validate_states(states, matrix):
    """Kiểm tra danh sách tên trạng thái."""

    if not isinstance(states, (list, tuple)):
        return False, "Danh sách trạng thái không hợp lệ."

    if len(states) != matrix.shape[0]:
        return False, "Số trạng thái không khớp với kích thước ma trận."

    if any(not isinstance(state, str) or not state.strip()
           for state in states):
        return False, "Tên trạng thái không được để trống."

    if len(set(states)) != len(states):
        return False, "Tên các trạng thái không được trùng nhau."

    return True, "Danh sách trạng thái hợp lệ."


def validate_initial_distribution(distribution, n_states):
    """Kiểm tra phân phối xác suất ban đầu."""

    try:
        values = np.asarray(distribution, dtype=float)

    except (ValueError, TypeError):
        return False, "Phân phối ban đầu phải chứa các giá trị số."

    if values.ndim != 1:
        return False, "Phân phối ban đầu phải là một vector."

    if len(values) != n_states:
        return False, "Số giá trị ban đầu không khớp số trạng thái."

    if not np.all(np.isfinite(values)):
        return False, "Phân phối ban đầu không được chứa NaN hoặc vô cực."

    if np.any(values < 0) or np.any(values > 1):
        return False, "Mỗi xác suất ban đầu phải nằm trong khoảng từ 0 đến 1."

    if not np.isclose(np.sum(values), 1.0, atol=1e-8):
        return False, "Tổng xác suất ban đầu phải bằng 1."

    return True, "Phân phối xác suất ban đầu hợp lệ."


def validate_simulation_parameters(steps, n_simulations):
    """Kiểm tra các thông số mô phỏng."""

    if not isinstance(steps, (int, np.integer)) or steps < 0:
        return False, "Số bước chuyển phải là số nguyên không âm."

    if not isinstance(n_simulations, (int, np.integer)):
        return False, "Số lần mô phỏng phải là số nguyên."

    if n_simulations <= 0:
        return False, "Số lần mô phỏng phải lớn hơn 0."

    return True, "Thông số mô phỏng hợp lệ."
