
import numpy as np
import matplotlib.pyplot as plt


# Cấu hình hiển thị tiếng Việt
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def plot_transition_matrix(matrix, states):
    """Vẽ ma trận xác suất chuyển trạng thái."""

    P = np.asarray(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))

    image = ax.imshow(
        P,
        cmap="YlGnBu",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(range(len(states)))
    ax.set_yticks(range(len(states)))

    ax.set_xticklabels(states, rotation=20)
    ax.set_yticklabels(states)

    ax.set_xlabel("Trạng thái tiếp theo")
    ax.set_ylabel("Trạng thái hiện tại")

    ax.set_title("MA TRẬN XÁC SUẤT CHUYỂN TRẠNG THÁI")

    for i in range(len(states)):
        for j in range(len(states)):

            ax.text(
                j,
                i,
                f"{P[i, j]:.2%}",
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Xác suất chuyển trạng thái"
    )

    fig.tight_layout()

    return fig


def plot_state_distribution(history, states):
    """Vẽ phân phối trạng thái theo thời gian."""

    history = np.asarray(history)

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, state in enumerate(states):

        ax.plot(
            range(len(history)),
            history[:, i] * 100,
            marker="o",
            markersize=3,
            label=state
        )

    ax.set_xlabel("Số bước chuyển")
    ax.set_ylabel("Xác suất (%)")

    ax.set_title(
        "SỰ THAY ĐỔI PHÂN PHỐI TRẠNG THÁI THEO THỜI GIAN"
    )

    ax.legend(title="Các trạng thái")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


def plot_comparison(theoretical, experimental, states):
    """So sánh kết quả lý thuyết và Monte Carlo."""

    x = np.arange(len(states))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - width / 2,
        np.asarray(theoretical) * 100,
        width,
        label="Lý thuyết"
    )

    ax.bar(
        x + width / 2,
        np.asarray(experimental) * 100,
        width,
        label="Mô phỏng Monte Carlo"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(states)

    ax.set_ylabel("Tỷ lệ (%)")

    ax.set_title(
        "SO SÁNH PHÂN PHỐI LÝ THUYẾT VÀ MÔ PHỎNG"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    return fig


def plot_student_path(path, states):
    """Vẽ quỹ đạo trạng thái của một sinh viên."""

    path = np.asarray(path)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.step(
        range(len(path)),
        path,
        where="post"
    )

    ax.set_yticks(range(len(states)))
    ax.set_yticklabels(states)

    ax.set_xlabel("Số bước chuyển")
    ax.set_ylabel("Trạng thái học tập")

    ax.set_title(
        "QUỸ ĐẠO TRẠNG THÁI HỌC TẬP CỦA SINH VIÊN"
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig
