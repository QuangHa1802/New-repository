
import pandas as pd


def create_statistics_report(
    states,
    counts,
    frequencies,
    theoretical=None
):
    """Tạo bảng báo cáo thống kê bằng tiếng Việt."""

    data = []

    for i, state in enumerate(states):

        row = {
            "Trạng thái": state,
            "Số lần xuất hiện": int(counts[i]),
            "Tỷ lệ thực nghiệm (%)": float(
                frequencies[i] * 100
            )
        }

        if theoretical is not None:

            row["Tỷ lệ lý thuyết (%)"] = float(
                theoretical[i] * 100
            )

            row["Sai lệch (điểm %)"] = float(
                abs(frequencies[i] - theoretical[i]) * 100
            )

        data.append(row)

    return pd.DataFrame(data)


def export_csv(dataframe):
    """Xuất báo cáo CSV hỗ trợ tiếng Việt."""

    return dataframe.to_csv(
        index=False,
        encoding="utf-8-sig"
    )


def export_txt(
    states,
    matrix,
    statistics,
    steps,
    n_simulations
):
    """Xuất báo cáo dạng văn bản tiếng Việt."""

    lines = []

    lines.append("BÁO CÁO MÔ PHỎNG MARKOVLAB")
    lines.append("=" * 50)

    lines.append(f"Số bước chuyển: {steps}")
    lines.append(f"Số lần mô phỏng: {n_simulations:,}")

    lines.append("\nMA TRẬN XÁC SUẤT CHUYỂN TRẠNG THÁI:")

    for row in matrix:
        lines.append(
            " | ".join(f"{value:.4f}" for value in row)
        )

    lines.append("\nKẾT QUẢ THỐNG KÊ:")

    for i, state in enumerate(states):

        lines.append(
            f"{state}: "
            f"{statistics['counts'][i]:,} lần, "
            f"{statistics['frequencies'][i] * 100:.2f}%"
        )

    lines.append("\nKẾT THÚC BÁO CÁO")

    return "\n".join(lines)
