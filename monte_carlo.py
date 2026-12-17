
import numpy as np


def simulate_one_student(matrix, initial_state, steps, rng=None):
    """Mô phỏng quá trình chuyển trạng thái của một sinh viên."""

    P = np.asarray(matrix, dtype=float)

    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Ma trận phải là ma trận vuông.")

    n_states = P.shape[0]

    if not isinstance(initial_state, (int, np.integer)):
        raise ValueError("Trạng thái ban đầu phải là số nguyên.")

    if initial_state < 0 or initial_state >= n_states:
        raise ValueError("Trạng thái ban đầu không hợp lệ.")

    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("Số bước phải là số nguyên không âm.")

    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Ma trận chứa xác suất không hợp lệ.")

    if np.any(P > 1) or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Ma trận xác suất không hợp lệ.")

    if rng is None:
        rng = np.random.default_rng()

    history = np.empty(steps + 1, dtype=int)
    history[0] = initial_state

    current_state = initial_state

    for step in range(steps):
        current_state = rng.choice(
            n_states,
            p=P[current_state]
        )

        history[step + 1] = current_state

    return history


def simulate_many_students(
    matrix,
    initial_state,
    steps,
    n_simulations=1000000,
    seed=42
):
    """
    Mô phỏng nhiều sinh viên bằng Monte Carlo.

    Chỉ lưu số lượng sinh viên ở mỗi trạng thái
    sau từng bước, không lưu toàn bộ quỹ đạo.
    """

    P = np.asarray(matrix, dtype=float)

    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("Ma trận phải là ma trận vuông.")

    n_states = P.shape[0]

    if not isinstance(initial_state, (int, np.integer)):
        raise ValueError("Trạng thái ban đầu phải là số nguyên.")

    if initial_state < 0 or initial_state >= n_states:
        raise ValueError("Trạng thái ban đầu không hợp lệ.")

    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("Số bước phải là số nguyên không âm.")

    if not isinstance(n_simulations, (int, np.integer)):
        raise ValueError("Số lần mô phỏng phải là số nguyên.")

    if n_simulations <= 0:
        raise ValueError("Số lần mô phỏng phải lớn hơn 0.")

    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Ma trận chứa xác suất không hợp lệ.")

    if np.any(P > 1) or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("Ma trận xác suất không hợp lệ.")

    rng = np.random.default_rng(seed)

    counts = np.zeros(
        (steps + 1, n_states),
        dtype=np.int64
    )

    # Ban đầu tất cả sinh viên ở cùng một trạng thái.
    current_states = np.full(
        n_simulations,
        initial_state,
        dtype=int
    )

    counts[0, initial_state] = n_simulations

    # Mô phỏng lần lượt từng bước.
    for step in range(1, steps + 1):

        next_states = np.empty(
            n_simulations,
            dtype=int
        )

        for state in range(n_states):

            mask = current_states == state
            number = np.count_nonzero(mask)

            if number > 0:

                next_states[mask] = rng.choice(
                    n_states,
                    size=number,
                    p=P[state]
                )

        current_states = next_states

        counts[step] = np.bincount(
            current_states,
            minlength=n_states
        )

    frequencies = counts / n_simulations

    return {
        "counts": counts,
        "frequencies": frequencies
    }
