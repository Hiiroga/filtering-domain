from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

from exercise_data import DEFAULT_IMAGE
from filters import CONVOLUTION_KERNEL, calculate_all, explain_pixel

PADDING_OPTIONS = {
    "Nol (zero padding)": "constant",
    "Refleksi": "reflect",
    "Nilai tepi terdekat": "edge",
}
ROUNDING_OPTIONS = {
    "Tanpa pembulatan": "none",
    "Bulat terdekat": "nearest",
    "Ke bawah (floor)": "floor",
    "Ke atas (ceil)": "ceil",
}
OPERATION_KEYS = {
    "Box filter": "box",
    "Weighted average": "weighted",
    "Median filter": "median",
    "Max filter": "max",
    "Min filter": "min",
    "Konvolusi": "convolution",
}


def numbered_frame(values: np.ndarray) -> pd.DataFrame:
    rows, cols = values.shape
    return pd.DataFrame(
        values,
        index=[f"r{i + 1}" for i in range(rows)],
        columns=[f"c{i + 1}" for i in range(cols)],
    )


def to_csv_bytes(values: np.ndarray) -> bytes:
    return numbered_frame(values).to_csv(index=True).encode("utf-8")


def results_zip(results: dict[str, np.ndarray]) -> bytes:
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, values in results.items():
            filename = name.lower().replace(" ", "_") + ".csv"
            archive.writestr(filename, to_csv_bytes(values))
    return memory.getvalue()


def main() -> None:
    st.set_page_config(page_title="Spatial Filter Calculator", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: #f6f8fb; color: #17202a; }
        .block-container { max-width: 1320px; padding-top: 2rem; }
        h1, h2, h3 { letter-spacing: 0; }
        [data-testid="stMetric"] { background: white; border: 1px solid #dde3ea; border-radius: 8px; padding: 12px; }
        [data-testid="stDataFrame"] { border: 1px solid #d8dee7; border-radius: 6px; }
        .note { border-left: 4px solid #2878b5; background: #edf5fb; padding: 10px 14px; border-radius: 4px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Kalkulator Spatial Filter")
    st.caption("CLO 2-CB Exercise - box, weighted average, median, max, min, dan konvolusi")

    identity_cols = st.columns(3)
    with identity_cols[0]:
        st.text_input("NIM", placeholder="Masukkan NIM")
    with identity_cols[1]:
        st.text_input("Nama", placeholder="Masukkan nama")
    with identity_cols[2]:
        st.text_input("Kelas", placeholder="Masukkan kelas")

    st.divider()
    input_col, settings_col = st.columns([1.55, 1], gap="large")
    with input_col:
        st.subheader("1. Citra Asli")
        st.caption("Klik dua kali pada sel untuk mengganti nilai. Preset diambil persis dari PDF soal.")
        if "editor_version" not in st.session_state:
            st.session_state.editor_version = 0
        if st.button("Kembalikan preset soal", use_container_width=False):
            st.session_state.editor_version += 1
            st.rerun()
        edited = st.data_editor(
            numbered_frame(DEFAULT_IMAGE),
            key=f"image_editor_{st.session_state.editor_version}",
            use_container_width=True,
            num_rows="fixed",
            column_config={
                f"c{i + 1}": st.column_config.NumberColumn(f"c{i + 1}", format="%.4g")
                for i in range(DEFAULT_IMAGE.shape[1])
            },
        )

    with settings_col:
        st.subheader("2. Pengaturan")
        padding_label = st.selectbox("Perlakuan batas citra", list(PADDING_OPTIONS))
        rounding_label = st.selectbox("Pembulatan hasil", list(ROUNDING_OPTIONS))
        st.markdown(
            '<div class="note">PDF tidak menyebutkan padding atau aturan pembulatan. '
            "Konfirmasi pengaturan yang diwajibkan dosen sebelum menyalin hasil.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Kernel pada soal", expanded=True):
            st.write("Box filter: setiap elemen bernilai `1/9`.")
            st.write("Weighted average: bobot dibagi `16`.")
            st.dataframe(
                numbered_frame(np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16),
                use_container_width=True,
            )
        with st.expander("Edit mask konvolusi"):
            kernel_frame = st.data_editor(
                numbered_frame(CONVOLUTION_KERNEL),
                key="kernel_editor",
                use_container_width=True,
                num_rows="fixed",
            )

    try:
        image = edited.to_numpy(dtype=float)
        kernel = kernel_frame.to_numpy(dtype=float)
        if not np.isfinite(image).all() or not np.isfinite(kernel).all():
            raise ValueError("Matriks tidak boleh memiliki sel kosong atau nilai nonnumerik.")
        padding = PADDING_OPTIONS[padding_label]
        rounding = ROUNDING_OPTIONS[rounding_label]
        results = calculate_all(image, padding, rounding, kernel)
    except (TypeError, ValueError) as exc:
        st.error(f"Input belum valid: {exc}")
        st.stop()

    st.divider()
    st.subheader("3. Hasil Perhitungan")
    result_tabs = st.tabs(list(results))
    for tab, (name, values) in zip(result_tabs, results.items()):
        with tab:
            st.dataframe(
                numbered_frame(values),
                use_container_width=True,
                column_config={
                    f"c{i + 1}": st.column_config.NumberColumn(format="%.4f")
                    for i in range(values.shape[1])
                },
            )
            st.download_button(
                f"Unduh {name} (CSV)",
                to_csv_bytes(values),
                file_name=name.lower().replace(" ", "_") + ".csv",
                mime="text/csv",
                key=f"download_{name}",
            )

    st.download_button(
        "Unduh semua hasil (ZIP)",
        results_zip(results),
        file_name="hasil_spatial_filter.zip",
        mime="application/zip",
        type="primary",
    )

    st.divider()
    st.subheader("4. Cek Perhitungan Satu Piksel")
    check_cols = st.columns(3)
    with check_cols[0]:
        selected_operation = st.selectbox("Operasi", list(OPERATION_KEYS))
    with check_cols[1]:
        selected_row = st.number_input("Baris", 1, image.shape[0], min(2, image.shape[0]))
    with check_cols[2]:
        selected_col = st.number_input("Kolom", 1, image.shape[1], min(2, image.shape[1]))

    detail = explain_pixel(
        image,
        int(selected_row) - 1,
        int(selected_col) - 1,
        OPERATION_KEYS[selected_operation],
        padding,
        rounding,
        kernel,
    )
    explanation_cols = st.columns(3)
    with explanation_cols[0]:
        st.write("**Area 3 x 3**")
        st.dataframe(numbered_frame(detail.neighborhood), use_container_width=True)
    with explanation_cols[1]:
        if detail.kernel_used is None:
            sorted_values = np.sort(detail.neighborhood.ravel())
            st.write("**Nilai terurut**")
            st.code("  ".join(f"{value:g}" for value in sorted_values))
        else:
            st.write("**Kernel efektif**")
            st.dataframe(numbered_frame(detail.kernel_used), use_container_width=True)
    with explanation_cols[2]:
        st.metric("Hasil sebelum pembulatan", f"{detail.raw_result:.6g}")
        st.metric("Hasil akhir", f"{detail.result:.6g}")
        if detail.products is not None:
            st.caption("Hasil berasal dari jumlah seluruh elemen area x kernel.")


if __name__ == "__main__":
    main()
