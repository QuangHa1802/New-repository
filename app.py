
import json
import numpy as np
import pandas as pd
import streamlit as st

from validation import validate_matrix
from markov import (
    calculate_distribution,
    find_stationary_distribution
)
from monte_carlo import (
    simulate_one_student,
    simulate_many_students
)
from statistics_analysis import (
    calculate_statistics,
    compare_distributions
)
from visualization import (
    plot_transition_matrix,
    plot_state_distribution,
    plot_comparison,
    plot_student_path
)
from report import (
    create_statistics_report,
    export_csv,
    export_txt
)


# =====================================
# 1. CAU HINH WEBSITE
# =====================================

st.set_page_config(
    page_title="MarkovLab - Mô phỏng Xích Markov",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #F7F9FC;
}

.main-title {
    color: #527C85;
    font-size: 40px;
    font-weight: 800;
}

.subtitle {
    color: #778899;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 1px solid #E6EAF0;
}

.stButton > button {
    background-color: #91C9C0;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #6FB3A8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# 2. DOC DU LIEU MAU
# =====================================

with open(
    "data/default_model.json",
    "r",
    encoding="utf-8"
) as file:

    du_lieu_mau = json.load(file)


# =====================================
# 3. TIEU DE WEBSITE
# =====================================

st.markdown(
    '<div class="main-title">📊 MarkovLab</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Nền tảng mô phỏng Xích Markov và Monte Carlo'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Khám phá sự thay đổi trạng thái học tập "
    "thông qua mô hình xác suất và mô phỏng thống kê."
)

st.divider()


# =====================================
# 4. KHU VUC THIET LAP
# =====================================

st.sidebar.title("⚙️ Thiết lập mô phỏng")

st.sidebar.info(
    "Tùy chỉnh số trạng thái, số bước chuyển "
    "và số lần mô phỏng."
)

so_trang_thai = st.sidebar.number_input(
    "Số lượng trạng thái",
    min_value=2,
    max_value=10,
    value=3,
    step=1
)

so_buoc = st.sidebar.number_input(
    "Số bước chuyển trạng thái",
    min_value=1,
    max_value=1000,
    value=36
)

thoi_luong = st.sidebar.number_input(
    "Thời lượng mỗi bước (phút)",
    min_value=1,
    max_value=120,
    value=5
)

so_lan_mo_phong = st.sidebar.number_input(
    "Số lần mô phỏng",
    min_value=100,
    max_value=1000000,
    value=1000000,
    step=100
)

st.sidebar.caption(
    "Tối đa 1.000.000 lần mô phỏng."
)


# =====================================
# 5. NHAP TEN TRANG THAI
# =====================================

st.header("1. Thiết lập trạng thái")

if so_trang_thai == 3:

    ten_mac_dinh = du_lieu_mau["trang_thai"]

else:

    ten_mac_dinh = [
        f"Trạng thái {i + 1}"
        for i in range(so_trang_thai)
    ]

ten_trang_thai = st.text_input(
    "Nhập tên các trạng thái (ngăn cách bằng dấu phẩy)",
    value=", ".join(ten_mac_dinh)
)

danh_sach_trang_thai = [
    ten.strip()
    for ten in ten_trang_thai.split(",")
]

if (
    len(danh_sach_trang_thai) != so_trang_thai
    or any(not ten for ten in danh_sach_trang_thai)
):

    st.error(
        "Số lượng tên trạng thái phải khớp với số trạng thái đã chọn."
    )

    st.stop()

if len(set(danh_sach_trang_thai)) != len(danh_sach_trang_thai):

    st.error("Tên các trạng thái không được trùng nhau.")

    st.stop()


# =====================================
# 6. NHAP MA TRAN XAC SUAT
# =====================================

st.header("2. Ma trận xác suất chuyển trạng thái")

st.write(
    "Nhập xác suất chuyển từ trạng thái hiện tại "
    "sang trạng thái tiếp theo."
)

if so_trang_thai == 3:

    ma_tran_mac_dinh = du_lieu_mau["ma_tran_xac_suat"]

else:

    ma_tran_mac_dinh = np.full(
        (so_trang_thai, so_trang_thai),
        1 / so_trang_thai
    ).tolist()

bang_ma_tran = pd.DataFrame(
    ma_tran_mac_dinh,
    index=danh_sach_trang_thai,
    columns=danh_sach_trang_thai
)

bang_da_sua = st.data_editor(
    bang_ma_tran,
    use_container_width=True,
    key=f"bang_ma_tran_{so_trang_thai}"
)

try:

    ma_tran = bang_da_sua.to_numpy(dtype=float)

    hop_le, thong_bao = validate_matrix(ma_tran)

except (ValueError, TypeError):

    ma_tran = None
    hop_le = False

    thong_bao = "Dữ liệu ma trận không hợp lệ."

if hop_le:

    st.success("✓ " + thong_bao)

else:

    st.error("✗ " + thong_bao)

st.caption(
    "Điều kiện: mỗi xác suất nằm trong khoảng từ 0 đến 1 "
    "và tổng xác suất mỗi hàng phải bằng 1."
)


# =====================================
# 7. TRANG THAI BAN DAU
# =====================================

st.header("3. Thiết lập trạng thái ban đầu")

trang_thai_ban_dau = st.selectbox(
    "Sinh viên bắt đầu ở trạng thái nào?",
    danh_sach_trang_thai
)

vi_tri_ban_dau = danh_sach_trang_thai.index(
    trang_thai_ban_dau
)

st.info(
    f"Trạng thái ban đầu: {trang_thai_ban_dau}"
)


# =====================================
# 8. NUT BAT DAU MO PHONG
# =====================================

st.divider()

bat_dau = st.button(
    "🚀 BẮT ĐẦU MÔ PHỎNG",
    use_container_width=True
)

if bat_dau:

    if not hop_le:

        st.error(
            "Vui lòng kiểm tra và sửa ma trận xác suất trước khi mô phỏng."
        )

    else:

        with st.spinner(
            "Đang thực hiện mô phỏng, vui lòng chờ..."
        ):

            phan_phoi_ban_dau = np.zeros(so_trang_thai)

            phan_phoi_ban_dau[vi_tri_ban_dau] = 1

            # Tinh phan phoi ly thuyet

            lich_su_ly_thuyet = calculate_distribution(
                phan_phoi_ban_dau,
                ma_tran,
                int(so_buoc)
            )

            # Chay mo phong Monte Carlo

            ket_qua_mo_phong = simulate_many_students(
                ma_tran,
                vi_tri_ban_dau,
                int(so_buoc),
                int(so_lan_mo_phong)
            )

            so_luong = ket_qua_mo_phong["counts"]

            tan_suat = ket_qua_mo_phong["frequencies"]

            # Thong ke tai buoc cuoi

            thong_ke = calculate_statistics(
                so_luong[-1],
                danh_sach_trang_thai
            )

            # So sanh hai phan phoi

            ket_qua_so_sanh = compare_distributions(
                lich_su_ly_thuyet[-1],
                tan_suat[-1],
                danh_sach_trang_thai
            )

            # Mo phong mot sinh vien

            quy_dao = simulate_one_student(
                ma_tran,
                vi_tri_ban_dau,
                int(so_buoc)
            )

            st.session_state["ket_qua"] = {
                "trang_thai": danh_sach_trang_thai,
                "ma_tran": ma_tran,
                "so_buoc": int(so_buoc),
                "thoi_luong": int(thoi_luong),
                "so_lan_mo_phong": int(so_lan_mo_phong),
                "so_luong": so_luong,
                "tan_suat": tan_suat,
                "ly_thuyet": lich_su_ly_thuyet,
                "thong_ke": thong_ke,
                "so_sanh": ket_qua_so_sanh,
                "quy_dao": quy_dao
            }


# =====================================
# 9. HIEN THI KET QUA
# =====================================

if "ket_qua" in st.session_state:

    kq = st.session_state["ket_qua"]

    trang_thai = kq["trang_thai"]
    ma_tran = kq["ma_tran"]

    so_luong = kq["so_luong"]
    tan_suat = kq["tan_suat"]

    ly_thuyet = kq["ly_thuyet"]

    thong_ke = kq["thong_ke"]
    so_sanh = kq["so_sanh"]

    quy_dao = kq["quy_dao"]

    st.divider()

    st.header("4. Kết quả mô phỏng")

    cot1, cot2, cot3 = st.columns(3)

    cot1.metric(
        "Số lần mô phỏng",
        f"{kq['so_lan_mo_phong']:,}"
    )

    cot2.metric(
        "Số bước chuyển",
        kq["so_buoc"]
    )

    cot3.metric(
        "Thời gian buổi học",
        f"{kq['so_buoc'] * kq['thoi_luong']} phút"
    )

    # Bang thong ke

    st.subheader("📋 Thống kê trạng thái ở bước cuối")

    bang_bao_cao = create_statistics_report(
        trang_thai,
        so_luong[-1],
        tan_suat[-1],
        ly_thuyet[-1]
    )

    st.dataframe(
        bang_bao_cao,
        use_container_width=True,
        hide_index=True
    )

    # Bieu do ma tran

    st.subheader("🎨 Ma trận xác suất chuyển trạng thái")

    st.pyplot(
        plot_transition_matrix(ma_tran, trang_thai)
    )

    # Bieu do phan phoi

    st.subheader("📈 Phân phối trạng thái theo thời gian")

    st.pyplot(
        plot_state_distribution(
            ly_thuyet,
            trang_thai
        )
    )

    # So sanh

    st.subheader("📊 So sánh lý thuyết và mô phỏng Monte Carlo")

    st.pyplot(
        plot_comparison(
            ly_thuyet[-1],
            tan_suat[-1],
            trang_thai
        )
    )

    # Quy dao

    st.subheader("👨‍🎓 Quỹ đạo trạng thái của một sinh viên")

    st.pyplot(
        plot_student_path(
            quy_dao,
            trang_thai
        )
    )

    # Nhan xet

    st.header("5. Nhận xét và đánh giá")

    trang_thai_noi_bat = thong_ke["most_common"]

    st.success(
        f"Trạng thái xuất hiện nhiều nhất ở bước cuối: "
        f"{trang_thai_noi_bat}."
    )

    st.write(
        f"Sai lệch lớn nhất giữa lý thuyết và mô phỏng: "
        f"{so_sanh['max_error']:.4f} điểm phần trăm."
    )

    st.write(
        "Sai lệch này phản ánh mức độ khác biệt giữa "
        "xác suất lý thuyết và tỷ lệ thực nghiệm "
        "tại bước cuối của mô phỏng."
    )

    # Phan phoi dung

    st.header("6. Phân phối dừng")

    try:

        phan_phoi_dung = find_stationary_distribution(
            ma_tran
        )

        bang_dung = pd.DataFrame({
            "Trạng thái": trang_thai,
            "Xác suất dừng (%)": phan_phoi_dung * 100
        })

        st.dataframe(
            bang_dung,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Phân phối dừng là phân phối thỏa mãn điều kiện πP = π."
        )

    except ValueError as loi:

        st.warning(
            f"Chưa xác định được phân phối dừng đáng tin cậy: {loi}"
        )

    # Xuat bao cao

    st.header("7. Xuất báo cáo")

    du_lieu_csv = export_csv(bang_bao_cao)

    du_lieu_txt = export_txt(
        trang_thai,
        ma_tran,
        {
            "counts": so_luong[-1],
            "frequencies": tan_suat[-1]
        },
        kq["so_buoc"],
        kq["so_lan_mo_phong"]
    )

    cot1, cot2 = st.columns(2)

    cot1.download_button(
        "📥 Tải báo cáo CSV",
        data=du_lieu_csv,
        file_name="bao_cao_markovlab.csv",
        mime="text/csv",
        use_container_width=True
    )

    cot2.download_button(
        "📥 Tải báo cáo TXT",
        data=du_lieu_txt,
        file_name="bao_cao_markovlab.txt",
        mime="text/plain",
        use_container_width=True
    )


else:

    st.info(
        "👋 Hãy thiết lập ma trận xác suất và nhấn "
        "'BẮT ĐẦU MÔ PHỎNG' để xem kết quả."
    )


# =====================================
# 10. CHAN TRANG
# =====================================

st.divider()

st.caption(
    "MarkovLab | Nền tảng mô phỏng Xích Markov và Monte Carlo"
)
