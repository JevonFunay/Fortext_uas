"""
Antarmuka Streamlit modern, minimalis, mudah dikustomisasi, dan ramah pengguna awam
untuk Tugas A Forensic Text (IT9443): Deteksi Dokumen Duplikat/Hampir Duplikat dengan Simhash.

Seluruh token warna, tipografi, label, dan preset UI dikelola terpusat di `ui_theme.py`.

Menjalankan aplikasi:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from comparison import (
    DEFAULT_DUPLICATE_MIN_PERCENT,
    DEFAULT_NEAR_DUPLICATE_MIN_PERCENT,
    DEFAULT_THRESHOLD,
    DEFAULT_THRESHOLD_OPERATOR,
    CorpusDocument,
    DocumentComparisonResult,
    SentencePairComparison,
    compare_all_document_pairs,
    compare_documents,
)
from prepare_corpus import load_clean_corpus
from simhash_core import (
    BIT_LENGTH_DEFAULT,
    DEFAULT_SHIFT_BITS,
    SHIFT_MODE_CIRCULAR,
    SHIFT_MODE_LOGICAL,
    SentenceFingerprint,
    build_document_fingerprints,
    hamming_distance,
    shift_right_bits,
)
from ui_theme import (
    APP_CONFIG,
    THEME_PRESETS,
    ThemePalette,
    build_theme_css,
    render_brand_header_html,
    render_kpi_strip_html,
    render_section_header_html,
    render_verdict_card_html,
    svg_icon,
)


SHINGLE_MODE_LABELS: Dict[str, str] = {
    "unigram": "Unigram — Per 1 Kata (Baku)",
    "unigram_bigram": "Unigram + Bigram",
}

SHIFT_MODE_LABELS: Dict[str, str] = {
    SHIFT_MODE_CIRCULAR: "Rotasi Kanan 2-Bit (Circular — Standar Tabel Simhash)",
    SHIFT_MODE_LOGICAL: "Shift Logis Kanan 2-Bit (B >> 2)",
}

THRESHOLD_OP_LABELS: Dict[str, str] = {
    "<": "Kurang dari (< K)",
    "<=": "Kurang dari atau sama dengan (<= K)",
}

BIT_LENGTH_OPTIONS: List[int] = [32, 64, 128]


def _effective_max_distance(k: int, operator: str) -> int:
    """Mengembalikan jarak Hamming maksimum yang masih diterima oleh aturan aktif."""
    return k - 1 if operator == "<" else k


def _describe_k(k: int, operator: str, bit_length: int) -> str:
    """Penjelasan singkat bahasa sehari-hari untuk nilai ambang jarak Hamming K."""
    max_d = _effective_max_distance(k, operator)
    if max_d < 0:
        return "Tidak ada pasangan yang cocok karena jarak Hamming selalu >= 0."
    if max_d == 0:
        return f"Hanya kalimat dengan sidik jari 100% sama persis (selisih 0 dari {bit_length} bit)."
    if max_d <= max(4, bit_length // 16):
        return f"Ketat / standar — menoleransi selisih 0–{max_d} dari {bit_length} bit."
    if max_d <= max(12, bit_length // 5):
        return f"Sedang / longgar — menangkap kalimat mirip (selisih 0–{max_d} dari {bit_length} bit)."
    return f"Sangat longgar (0–{max_d} dari {bit_length} bit) — rawan kecocokan kebetulan."


def _set_threshold_preset(value: int) -> None:
    """Callback untuk menyinkronkan tombol preset dengan slider Ambang Jarak Hamming."""
    st.session_state["hamming_k"] = value


def _on_threshold_operator_change() -> None:
    """Menjaga agar jarak efektif tetap konsisten saat operator '<' dan '<=' diubah."""
    prev_op = st.session_state.get("_prev_threshold_op", DEFAULT_THRESHOLD_OPERATOR)
    new_op = st.session_state.get("threshold_op", DEFAULT_THRESHOLD_OPERATOR)
    bit_length = int(st.session_state.get("bit_length", BIT_LENGTH_DEFAULT))
    current_k = int(st.session_state.get("hamming_k", DEFAULT_THRESHOLD))

    if prev_op == "<" and new_op == "<=":
        st.session_state["hamming_k"] = max(0, current_k - 1)
    elif prev_op == "<=" and new_op == "<":
        st.session_state["hamming_k"] = min(bit_length, current_k + 1)

    st.session_state["_prev_threshold_op"] = new_op


def _build_fingerprint_df(
    sentences: List[SentenceFingerprint],
    sort_by_decimal: bool = False,
) -> pd.DataFrame:
    """Menyusun tabel kalimat beserta fingerprint biner b-bit dan desimal presisi penuh."""
    ordered = (
        sorted(sentences, key=lambda s: (s.fingerprint_dec, s.index))
        if sort_by_decimal
        else list(sentences)
    )
    bit_len = ordered[0].bit_length if ordered else BIT_LENGTH_DEFAULT
    return pd.DataFrame(
        [
            {
                "Indeks": new_idx if sort_by_decimal else s.index,
                "ID Kalimat": s.sentence_id,
                "Teks Kalimat": s.original_text,
                f"Fingerprint Biner ({bit_len}-bit)": s.fingerprint_bin,
                # Disimpan sebagai string agar angka 64/128-bit tidak dibulatkan di browser.
                "Fingerprint Desimal": str(s.fingerprint_dec),
            }
            for new_idx, s in enumerate(ordered, start=1)
        ]
    )


def _find_closest_pair(
    sentences_a: List[SentenceFingerprint],
    sentences_b: List[SentenceFingerprint],
    bit_length: int = BIT_LENGTH_DEFAULT,
) -> Optional[Tuple[int, str, str]]:
    """Mencari jarak Hamming terkecil di antara dua dokumen untuk informasi bantu."""
    if not sentences_a or not sentences_b:
        return None
    best_dist = bit_length + 1
    best_a, best_b = "", ""
    for sa in sentences_a:
        for sb in sentences_b:
            dist = hamming_distance(sa.fingerprint_dec, sb.fingerprint_dec)
            if dist < best_dist:
                best_dist, best_a, best_b = dist, sa.sentence_id, sb.sentence_id
    return best_dist, best_a, best_b


def _render_side_by_side_sentences(res: DocumentComparisonResult) -> None:
    """Menampilkan kalimat Dokumen A dan B berdampingan dengan penanda warna lembut."""
    matched_a: Dict[str, SentencePairComparison] = {
        p.sentence_a.sentence_id: p for p in res.matched_pairs
    }
    matched_b: Dict[str, SentencePairComparison] = {
        p.sentence_b.sentence_id: p for p in res.matched_pairs
    }
    cand_a = {p.sentence_a.sentence_id for p in res.candidate_pairs}
    cand_b = {p.sentence_b.sentence_id for p in res.candidate_pairs}

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**{res.doc_a.doc_id} — {res.doc_a.sumber}** ({res.total_sentences_a} kalimat)")
        if not res.sentences_a:
            st.info("Dokumen A kosong (0 kalimat).")
        for s in res.sentences_a:
            if s.sentence_id in matched_a:
                p = matched_a[s.sentence_id]
                cls = "ft-sent ft-sent--match"
                meta = f"{s.sentence_id}  •  Cocok dengan {p.sentence_b.sentence_id} (selisih {p.hamming_distance} bit)"
            elif s.sentence_id in cand_a:
                cls = "ft-sent ft-sent--cand"
                meta = f"{s.sentence_id}  •  Kandidat tambahan (tidak dihitung ulang)"
            else:
                cls = "ft-sent"
                meta = s.sentence_id
            st.markdown(
                f'<div class="{cls}">'
                f'<div class="ft-sent-meta">{html.escape(meta)}</div>'
                f"<div>{html.escape(s.original_text)}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    with col_b:
        st.markdown(f"**{res.doc_b.doc_id} — {res.doc_b.sumber}** ({res.total_sentences_b} kalimat)")
        if not res.sentences_b:
            st.info("Dokumen B kosong (0 kalimat).")
        for s in res.sentences_b:
            if s.sentence_id in matched_b:
                p = matched_b[s.sentence_id]
                cls = "ft-sent ft-sent--match"
                meta = f"{s.sentence_id}  •  Cocok dengan {p.sentence_a.sentence_id} (selisih {p.hamming_distance} bit)"
            elif s.sentence_id in cand_b:
                cls = "ft-sent ft-sent--cand"
                meta = f"{s.sentence_id}  •  Kandidat tambahan (tidak dihitung ulang)"
            else:
                cls = "ft-sent"
                meta = s.sentence_id
            st.markdown(
                f'<div class="{cls}">'
                f'<div class="ft-sent-meta">{html.escape(meta)}</div>'
                f"<div>{html.escape(s.original_text)}</div>"
                "</div>",
                unsafe_allow_html=True,
            )


def _render_shift_and_sort_stage(res: DocumentComparisonResult) -> None:
    """Merender rincian lengkap Langkah 14 (2 >> B) dan Langkah 15 (Sortir Desimal + Update Indeks)."""
    stage = res.shift_sort_stage
    mode_label = SHIFT_MODE_LABELS[stage.shift_mode]

    st.markdown(
        render_kpi_strip_html(
            [
                (
                    "Tahap 1 — Fingerprint Asli",
                    f"{res.similarity_percent:.2f}%",
                    f"{res.matched_pair_count} cocok 1-ke-1 ({res.candidate_pair_count} kandidat)",
                ),
                (
                    f"Tahap 2 — Shift {stage.shift_bits}>>B",
                    f"{stage.shifted_similarity_percent:.2f}%",
                    f"{len(stage.shifted_matched_pairs)} cocok 1-ke-1 ({len(stage.shifted_candidate_pairs)} kandidat)",
                ),
                (
                    "Tahap 3 — Tetangga Terurut",
                    f"{len(stage.sorted_cross_doc_adjacent_candidates)} pasang",
                    f"Lintas dokumen lolos ambang dari {len(stage.sorted_adjacent_pairs)} tetangga",
                ),
                (
                    "Tahap 3 — Penuh Indeks Baru",
                    f"{stage.sorted_similarity_percent:.2f}%",
                    f"{len(stage.sorted_matched_pairs)} cocok 1-ke-1 ({len(stage.sorted_all_candidate_pairs)} kandidat)",
                ),
            ]
        ),
        unsafe_allow_html=True,
    )

    if stage.shift_mode == SHIFT_MODE_CIRCULAR:
        st.info(
            f"**Mode Aktif: {mode_label}.** "
            f"Dua bit paling kanan dipindahkan ke posisi paling kiri (seluruh {res.bit_length} bit utuh), "
            "nilai desimal diperbarui, lalu diurutkan dari kecil ke tinggi dan indeks diperbarui "
            "(metode tabel terurut Simhash agar pasangan mirip menjadi bersebelahan)."
        )
    else:
        st.info(
            f"**Mode Aktif: {mode_label}.** "
            "Dua bit paling kanan digeser keluar dan dua bit paling kiri diisi `00` (`B >> 2`), "
            "nilai desimal menjadi `floor(desimal / 4)`, lalu jarak Hamming dihitung ulang sebelum dan sesudah sortir."
        )

    if res.is_empty_comparison:
        st.warning("Salah satu atau kedua dokumen kosong (0 kalimat), sehingga tabel Shift 2>>B & Sortir Indeks kosong.")
        return

    # --- 2 SHIFT KE KANAN (2 >> B) ---
    st.markdown("#### Operasi 2 Shift ke Kanan (`2 >> B`), Update Desimal & Hitung Ulang Hamming")
    shift_doc_choice = st.radio(
        "Lihat perubahan fingerprint hasil `2 >> B` untuk:",
        options=["Dokumen A", "Dokumen B"],
        horizontal=True,
        key="radio_shift_doc",
    )
    target_shifted = stage.shifted_a if shift_doc_choice == "Dokumen A" else stage.shifted_b
    shifted_df = pd.DataFrame(
        [
            {
                "Indeks": item.base.index,
                "ID Kalimat": item.base.sentence_id,
                f"Biner Asli ({res.bit_length}-bit)": item.base.fingerprint_bin,
                "Desimal Asli": str(item.base.fingerprint_dec),
                f"Biner 2 >> B ({res.bit_length}-bit)": item.shifted_bin,
                "Desimal Baru": str(item.shifted_dec),
            }
            for item in target_shifted
        ]
    )
    st.dataframe(shifted_df, width="stretch", hide_index=True)

    if stage.shifted_candidate_pairs:
        st.markdown(
            f"**Hasil Hitung Ulang Jarak Hamming Setelah `2 >> B` ({len(stage.shifted_candidate_pairs)} pasangan memenuhi `{res.threshold_rule}`):**"
        )
        shifted_pairs_df = pd.DataFrame(
            [
                {
                    "ID A": p.sentence_a.base.sentence_id,
                    "ID B": p.sentence_b.base.sentence_id,
                    "Jarak Hamming (2>>B)": p.hamming_distance,
                    "Status": "Dipakai (1-ke-1)" if p.is_matched_one_to_one else "Kandidat Tambahan",
                    "Hasil XOR (Biner)": p.xor_bin,
                }
                for p in stage.shifted_candidate_pairs
            ]
        )
        st.dataframe(shifted_pairs_df, width="stretch", hide_index=True)
    else:
        st.caption(f"Tidak ada pasangan yang memenuhi `{res.threshold_rule}` setelah operasi `2 >> B`.")

    st.divider()

    # --- SORTIR DESIMAL KECIL -> TINGGI, UPDATE INDEKS, HITUNG ULANG HAMMING ---
    st.markdown("#### Sortir Nilai Desimal Kecil → Tinggi, Update Indeks & Hitung Ulang Hamming")

    combined_df = pd.DataFrame(
        [
            {
                "Indeks Baru": entry.combined_index,
                "Sumber": f"Dok {entry.side} ({res.doc_a.doc_id if entry.side == 'A' else res.doc_b.doc_id})",
                "ID Kalimat": entry.shifted.base.sentence_id,
                "Indeks Lama": entry.shifted.base.index,
                "Indeks Baru (Per Dok)": entry.shifted.sorted_index,
                "Desimal Baru (Urut Naik)": str(entry.shifted.shifted_dec),
                f"Biner 2 >> B ({res.bit_length}-bit)": entry.shifted.shifted_bin,
            }
            for entry in stage.combined_sorted
        ]
    )
    st.markdown("**1) Tabel Gabungan Terurut (Desimal Kecil → Tinggi & Indeks Diperbarui):**")
    st.dataframe(combined_df, width="stretch", hide_index=True)

    st.markdown("**2) Hitung Ulang Jarak Hamming Antar Tetangga Berdekatan (Indeks Baru `k` vs `k+1`):**")
    only_cross_adj = st.checkbox(
        "Hanya tampilkan pasangan tetangga lintas dokumen (Dok A ↔ Dok B)",
        value=False,
        key="only_cross_adj",
    )
    adj_rows = [
        p
        for p in stage.sorted_adjacent_pairs
        if (p.is_cross_document if only_cross_adj else True)
    ]
    if adj_rows:
        adj_df = pd.DataFrame(
            [
                {
                    "Indeks Baru": f"#{p.entry_prev.combined_index} vs #{p.entry_curr.combined_index}",
                    "Entri 1": f"Dok {p.entry_prev.side} ({p.entry_prev.shifted.base.sentence_id})",
                    "Entri 2": f"Dok {p.entry_curr.side} ({p.entry_curr.shifted.base.sentence_id})",
                    "Lintas Dokumen": "Ya" if p.is_cross_document else "Tidak",
                    "Jarak Hamming": p.hamming_distance,
                    "Lolos Ambang": "Mirip" if p.is_candidate else "Tidak",
                    "Hasil XOR (Biner)": p.xor_bin,
                }
                for p in adj_rows
            ]
        )
        st.dataframe(adj_df, width="stretch", hide_index=True)
    else:
        st.caption("Tidak ada pasangan tetangga berdekatan pada filter yang dipilih.")

    st.markdown("**3) Hitung Ulang Jarak Hamming Seluruh Pasangan Dok A × Dok B (Indeks Baru Terbarui):**")
    if stage.sorted_all_candidate_pairs:
        sorted_all_df = pd.DataFrame(
            [
                {
                    "Indeks Baru A": p.sentence_a.sorted_index,
                    "ID A": p.sentence_a.base.sentence_id,
                    "Indeks Baru B": p.sentence_b.sorted_index,
                    "ID B": p.sentence_b.base.sentence_id,
                    "Jarak Hamming": p.hamming_distance,
                    "Status": "Dipakai (1-ke-1)" if p.is_matched_one_to_one else "Kandidat Tambahan",
                    "Hasil XOR (Biner)": p.xor_bin,
                }
                for p in stage.sorted_all_candidate_pairs
            ]
        )
        st.dataframe(sorted_all_df, width="stretch", hide_index=True)
    else:
        st.caption(f"Tidak ada pasangan Dok A × Dok B yang memenuhi `{res.threshold_rule}` pada indeks terbarui.")


def _render_sidebar() -> Tuple[int, str, str, int, str, bool, float, float, ThemePalette]:
    """Merender panel kontrol sidebar yang rapi, mudah dipahami, dan mudah dikustomisasi."""
    if "bit_length" not in st.session_state:
        st.session_state["bit_length"] = BIT_LENGTH_DEFAULT
    if "threshold_op" not in st.session_state:
        st.session_state["threshold_op"] = DEFAULT_THRESHOLD_OPERATOR
    if "_prev_threshold_op" not in st.session_state:
        st.session_state["_prev_threshold_op"] = st.session_state["threshold_op"]
    if "hamming_k" not in st.session_state:
        st.session_state["hamming_k"] = int(APP_CONFIG["default_threshold"])

    with st.sidebar:
        st.markdown(
            f'<div class="ft-section-title" style="margin-top:0;">'
            f'{svg_icon("sliders", 17)} Pengaturan Analisis</div>',
            unsafe_allow_html=True,
        )

        threshold_operator = st.radio(
            "Aturan Ambang",
            options=["<", "<="],
            format_func=lambda op: THRESHOLD_OP_LABELS[op],
            key="threshold_op",
            on_change=_on_threshold_operator_change,
            help="Pilih perbandingan jarak Hamming: ketat (< K) atau inklusif (<= K).",
        )

        bit_length_active = int(st.session_state["bit_length"])
        min_k = 1 if threshold_operator == "<" else 0
        if st.session_state["hamming_k"] < min_k:
            st.session_state["hamming_k"] = min_k
        if st.session_state["hamming_k"] > bit_length_active:
            st.session_state["hamming_k"] = bit_length_active

        # Preset cepat untuk pengguna biasa (1 klik langsung ubah slider K).
        st.caption("Pilih tingkat ketelitian cepat:")
        preset_cols = st.columns(3)
        preset_key = "threshold_presets_lt" if threshold_operator == "<" else "threshold_presets_le"
        presets = APP_CONFIG[preset_key]
        for col, (label, val, tip) in zip(preset_cols, presets):
            clamped_val = min(val, bit_length_active)
            col.button(
                f"{label} ({clamped_val})",
                key=f"preset_{threshold_operator}_{clamped_val}",
                on_click=_set_threshold_preset,
                args=(clamped_val,),
                help=tip,
                width="stretch",
            )

        threshold = st.slider(
            "Ambang Jarak Hamming (K)",
            min_value=min_k,
            max_value=bit_length_active,
            step=1,
            key="hamming_k",
            help="Batas selisih bit agar dua kalimat dianggap mirip sesuai aturan aktif.",
        )
        rule_html = f"Jarak Hamming {html.escape(threshold_operator)} {threshold}"
        st.markdown(
            f'<div class="ft-rule-box">'
            f"<strong>Aturan aktif: {rule_html}</strong><br>"
            f"{html.escape(_describe_k(threshold, threshold_operator, bit_length_active))}"
            "</div>",
            unsafe_allow_html=True,
        )

        shingle_mode = st.selectbox(
            "Mode Pemecahan Kata (Shingle)",
            options=["unigram", "unigram_bigram"],
            format_func=lambda m: SHINGLE_MODE_LABELS[m],
            key="shingle_mode",
            help="Unigram memecah kalimat per 1 kata; Unigram + Bigram menambahkan pasangan 2 kata berurutan.",
        )

        shift_mode = st.selectbox(
            "Mode 2 Shift Kanan (2 >> B)",
            options=[SHIFT_MODE_CIRCULAR, SHIFT_MODE_LOGICAL],
            format_func=lambda m: SHIFT_MODE_LABELS[m],
            key="shift_mode",
            help="Rotasi kanan 2 bit mempertahankan seluruh bit (standar tabel Simhash Manku); Shift logis menggeser B >> 2.",
        )

        # Kustomisasi tampilan, dimensi b, & batas kategori (dilipat agar sidebar tetap tenang).
        with st.expander("Kustomisasi Dimensi, Tampilan & Kategori"):
            bit_length = st.selectbox(
                "Dimensi Vektor (b bit)",
                options=BIT_LENGTH_OPTIONS,
                format_func=lambda b: f"{b} bit" + (" (Baku)" if b == BIT_LENGTH_DEFAULT else ""),
                key="bit_length",
                help="Menentukan dimensi b vektor Simhash dan panjang biner fingerprint (32, 64, atau 128 bit).",
            )
            if bit_length != bit_length_active:
                st.rerun()

            theme_name = st.selectbox(
                "Tema Warna",
                options=list(THEME_PRESETS.keys()),
                index=0,
                key="theme_name",
                help="Ubah palet warna seluruh antarmuka secara langsung (token juga bisa diedit di ui_theme.py).",
            )
            theme = THEME_PRESETS[theme_name]
            st.caption(theme.description)

            sort_by_decimal = st.checkbox(
                "Urutkan tabel fingerprint asli menurut desimal",
                value=False,
                key="sort_by_decimal",
                help="Mengurutkan tampilan tabel fingerprint asli secara menaik.",
            )

            st.markdown("**Batas Kategori Kemiripan***")
            if "dup_min" not in st.session_state:
                st.session_state["dup_min"] = DEFAULT_DUPLICATE_MIN_PERCENT
            duplicate_min = st.slider(
                "Minimum Duplikat (%)",
                min_value=50.0,
                max_value=100.0,
                step=5.0,
                key="dup_min",
            )
            max_near = min(95.0, duplicate_min - 5.0)
            if "near_dup_min" not in st.session_state:
                st.session_state["near_dup_min"] = min(DEFAULT_NEAR_DUPLICATE_MIN_PERCENT, max_near)
            elif st.session_state["near_dup_min"] > max_near:
                st.session_state["near_dup_min"] = max_near
            near_duplicate_min = st.slider(
                "Minimum Hampir Duplikat (%)",
                min_value=5.0,
                max_value=max_near,
                step=5.0,
                key="near_dup_min",
            )
            st.caption(
                "*Batas kategori adalah label bantu interpretasi yang dapat disesuaikan, bukan vonis plagiarisme."
            )

        st.divider()
        st.caption(
            f"Catatan Forensik: Hasil menunjukkan kemiripan teks berbasis Simhash {bit_length}-bit, "
            "bukan vonis plagiarisme terhadap penerbit."
        )

    return (
        threshold,
        threshold_operator,
        shingle_mode,
        bit_length,
        shift_mode,
        sort_by_decimal,
        duplicate_min,
        near_duplicate_min,
        theme,
    )


def main() -> None:
    st.set_page_config(
        page_title=str(APP_CONFIG["page_title"]),
        layout="wide",
    )

    (
        threshold,
        threshold_operator,
        shingle_mode,
        bit_length,
        shift_mode,
        sort_by_decimal,
        duplicate_min,
        near_duplicate_min,
        theme,
    ) = _render_sidebar()

    st.markdown(build_theme_css(theme), unsafe_allow_html=True)

    st.markdown(render_brand_header_html(), unsafe_allow_html=True)

    corpus_docs = load_clean_corpus()

    tab_banding, tab_semua, tab_korpus = st.tabs(
        [
            "Bandingkan 2 Dokumen",
            "Semua 10 Pasangan",
            "Korpus & Inspeksi Simhash",
        ]
    )

    # ==================================================================
    # TAB 1: BANDINGKAN 2 DOKUMEN
    # ==================================================================
    with tab_banding:
        with st.container(border=True):
            c_top1, c_top2 = st.columns([3, 2])
            with c_top1:
                st.markdown("**Pilih dua dokumen berita yang ingin dibandingkan**")
            with c_top2:
                include_empty_demo = st.checkbox(
                    "Sertakan Dokumen Uji Kosong (D0)",
                    value=False,
                    key="include_empty_demo",
                    help="Aktifkan untuk menguji bahwa program tetap aman bila menerima dokumen kosong.",
                )

            selectable_docs = list(corpus_docs)
            if include_empty_demo:
                selectable_docs.append(
                    CorpusDocument(
                        doc_id="D0",
                        filename="uji_kosong.txt",
                        sumber="Uji Dokumen Kosong",
                        judul="(Dokumen Kosong)",
                        text="",
                    )
                )
            docs_by_id = {d.doc_id: d for d in selectable_docs}
            doc_ids = list(docs_by_id.keys())

            sel_a, sel_b = st.columns(2)
            with sel_a:
                doc_a_id = st.selectbox(
                    "Dokumen A",
                    options=doc_ids,
                    index=0,
                    format_func=lambda did: docs_by_id[did].display_label if did in docs_by_id else did,
                    key="select_doc_a",
                )
            with sel_b:
                doc_b_id = st.selectbox(
                    "Dokumen B",
                    options=doc_ids,
                    index=2 if len(doc_ids) > 2 else 0,
                    format_func=lambda did: docs_by_id[did].display_label if did in docs_by_id else did,
                    key="select_doc_b",
                )

        res = compare_documents(
            doc_a=docs_by_id[doc_a_id],
            doc_b=docs_by_id[doc_b_id],
            threshold=threshold,
            threshold_operator=threshold_operator,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
            duplicate_min_percent=duplicate_min,
            near_duplicate_min_percent=near_duplicate_min,
            shift_bits=DEFAULT_SHIFT_BITS,
            shift_mode=shift_mode,
        )

        if res.notice:
            st.warning(res.notice)

        headline = f"{res.doc_a.sumber} ({res.doc_a.doc_id}) dibandingkan dengan {res.doc_b.sumber} ({res.doc_b.doc_id})"
        if res.is_empty_comparison:
            explanation_html = (
                "Salah satu atau kedua dokumen tidak berisi kalimat, sehingga persentase kemiripan "
                "ditetapkan <strong>0.00%</strong>."
            )
        elif res.matched_pair_count > 0:
            explanation_html = (
                f"Dari <strong>{res.total_sentences_a} kalimat</strong> di {html.escape(res.doc_a.sumber)} dan "
                f"<strong>{res.total_sentences_b} kalimat</strong> di {html.escape(res.doc_b.sumber)}, "
                f"ditemukan <strong>{res.matched_pair_count} pasang kalimat cocok satu-ke-satu</strong> "
                f"pada aturan <code>{html.escape(res.threshold_rule)}</code>. "
                f"Cakupan isi: <strong>{res.coverage_a_percent:.1f}%</strong> pada Dokumen A dan "
                f"<strong>{res.coverage_b_percent:.1f}%</strong> pada Dokumen B."
            )
        else:
            closest = _find_closest_pair(res.sentences_a, res.sentences_b, bit_length=res.bit_length)
            closest_html = ""
            if closest is not None:
                needed_k = closest[0] + 1 if threshold_operator == "<" else closest[0]
                needed_k = min(res.bit_length, needed_k)
                closest_html = (
                    f" Pasangan kalimat paling mendekati adalah <code>{html.escape(closest[1])}</code> dan "
                    f"<code>{html.escape(closest[2])}</code> dengan selisih <strong>{closest[0]} dari {res.bit_length} bit</strong> "
                    f"(pilih preset <strong>Longgar</strong> atau geser ambang K ke <strong>{needed_k}</strong> di panel kiri untuk melihatnya)."
                )
            explanation_html = (
                f"Pada aturan <code>{html.escape(res.threshold_rule)}</code>, belum ada pasangan kalimat yang "
                f"memenuhi batas kemiripan dari <strong>{res.total_sentences_a}</strong> vs "
                f"<strong>{res.total_sentences_b}</strong> kalimat.{closest_html}"
            )

        st.markdown(
            render_verdict_card_html(
                similarity_percent=res.similarity_percent,
                category=res.category,
                headline=headline,
                explanation_html=explanation_html,
                theme=theme,
                is_empty=res.is_empty_comparison,
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_kpi_strip_html(
                [
                    (
                        "Kalimat (Dok A / Dok B)",
                        f"{res.total_sentences_a} / {res.total_sentences_b}",
                        f"{res.total_pairs_evaluated} kombinasi kalimat diperiksa",
                    ),
                    (
                        "Kandidat / Cocok 1-ke-1",
                        f"{res.candidate_pair_count} / {res.matched_pair_count}",
                        "Cocok 1-ke-1 dipakai untuk persentase",
                    ),
                    (
                        "Cakupan Dokumen A",
                        f"{res.coverage_a_percent:.1f}%",
                        f"{res.matched_pair_count} dari {res.total_sentences_a} kalimat",
                    ),
                    (
                        "Cakupan Dokumen B",
                        f"{res.coverage_b_percent:.1f}%",
                        f"{res.matched_pair_count} dari {res.total_sentences_b} kalimat",
                    ),
                ]
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Dimensi vektor b = {res.bit_length} bit • Kategori memakai batas yang dapat dikustomisasi "
            f"(Duplikat >= {res.duplicate_min_percent:.0f}%, Hampir Duplikat >= {res.near_duplicate_min_percent:.0f}%) "
            "— bukan vonis plagiarisme."
        )

        st.markdown(
            render_section_header_html(
                "compare",
                "Detail Hasil Perbandingan",
                "Pilih tampilan: pasangan mirip (XOR), baca artikel berdampingan, tabel fingerprint, atau Shift 2>>B & Sortir Indeks.",
            ),
            unsafe_allow_html=True,
        )
        view_labels = {
            "pairs": f"Pasangan Kalimat Mirip ({res.candidate_pair_count})",
            "side_by_side": "Baca Artikel Berdampingan (Highlight)",
            "fingerprints": f"Tabel Fingerprint ({res.bit_length}-bit)",
            "shift_sort": "Shift 2>>B & Sortir Indeks",
        }
        view_mode = st.radio(
            "Tampilan detail:",
            options=["pairs", "side_by_side", "fingerprints", "shift_sort"],
            format_func=lambda key: view_labels[key],
            horizontal=True,
            label_visibility="collapsed",
            key="detail_view_mode",
        )

        if view_mode == "pairs":
            if res.candidate_pairs:
                only_1_to_1 = st.checkbox(
                    f"Hanya tampilkan pasangan cocok 1-ke-1 ({res.matched_pair_count} pasang)",
                    value=False,
                    key="only_1_to_1",
                )
                shown = res.matched_pairs if only_1_to_1 else res.candidate_pairs
                pair_df = pd.DataFrame(
                    [
                        {
                            "ID A": p.sentence_a.sentence_id,
                            "ID B": p.sentence_b.sentence_id,
                            "Jarak Hamming": p.hamming_distance,
                            "Kemiripan Bit (%)": round(
                                ((res.bit_length - p.hamming_distance) / float(res.bit_length)) * 100.0,
                                1,
                            ),
                            "Status": "Dipakai (1-ke-1)" if p.is_matched_one_to_one else "Kandidat Tambahan",
                            "Hasil XOR (Biner)": p.xor_bin,
                            "Teks Kalimat A": p.sentence_a.original_text,
                            "Teks Kalimat B": p.sentence_b.original_text,
                        }
                        for p in shown
                    ]
                )
                st.dataframe(
                    pair_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Kemiripan Bit (%)": st.column_config.ProgressColumn(
                            "Kemiripan Bit",
                            format="%.1f%%",
                            min_value=0,
                            max_value=100,
                        )
                    },
                )
            else:
                st.info(
                    f"Belum ada pasangan kalimat dengan `{res.threshold_rule}`. "
                    "Gunakan preset di sidebar atau naikkan slider K untuk mengeksplorasi kemiripan sebagian."
                )

        elif view_mode == "side_by_side":
            st.caption(
                "Warna hijau = kalimat cocok 1-ke-1 • Warna kuning = kandidat tambahan • Polos = belum cocok pada ambang saat ini."
            )
            _render_side_by_side_sentences(res)

        elif view_mode == "fingerprints":
            fp_choice = st.radio(
                "Pilih dokumen:",
                options=["Dokumen A", "Dokumen B"],
                horizontal=True,
                key="radio_fp_doc",
            )
            target_sentences = res.sentences_a if fp_choice == "Dokumen A" else res.sentences_b
            if target_sentences:
                if sort_by_decimal:
                    st.caption("Diurutkan berdasarkan nilai desimal fingerprint menaik.")
                st.dataframe(
                    _build_fingerprint_df(target_sentences, sort_by_decimal=sort_by_decimal),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Dokumen yang dipilih kosong (0 kalimat).")

        else:
            _render_shift_and_sort_stage(res)

        with st.expander("Lihat rumus persentase kemiripan dan pencocokan satu-ke-satu"):
            st.latex(r"\text{Persentase Kemiripan} = \frac{2 \times M}{N_A + N_B} \times 100\%")
            st.markdown(
                f"""
                - **Pasangan Kandidat (`{res.candidate_pair_count}`)**: semua pasangan kalimat yang memenuhi `{res.threshold_rule}`.
                - **Pasangan Cocok Satu-ke-Satu (`M = {res.matched_pair_count}`)**: dipilih dari jarak Hamming terkecil terlebih dahulu agar setiap kalimat hanya dihitung **maksimal 1 kali** (`M <= min(N_A, N_B)`).
                - **Perhitungan saat ini:** `(2 × {res.matched_pair_count}) / ({res.total_sentences_a} + {res.total_sentences_b}) × 100%` = **`{res.similarity_percent:.2f}%`**.
                """
            )

    # ==================================================================
    # TAB 2: SEMUA 10 PASANGAN UNIK
    # ==================================================================
    with tab_semua:
        all_results = compare_all_document_pairs(
            documents=corpus_docs,
            threshold=threshold,
            threshold_operator=threshold_operator,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
            duplicate_min_percent=duplicate_min,
            near_duplicate_min_percent=near_duplicate_min,
            shift_bits=DEFAULT_SHIFT_BITS,
            shift_mode=shift_mode,
        )
        n_dup = sum(1 for r in all_results if r.category == "Duplikat")
        n_near = sum(1 for r in all_results if r.category == "Hampir Duplikat")
        n_low = sum(1 for r in all_results if r.category == "Kemiripan Rendah")

        st.markdown(
            render_kpi_strip_html(
                [
                    ("Total Pasangan Unik", f"{len(all_results)} pasangan", "Dari 5 dokumen korpus: C(5, 2)"),
                    ("Duplikat*", f"{n_dup} pasangan", f"Persentase >= {duplicate_min:.0f}%"),
                    ("Hampir Duplikat*", f"{n_near} pasangan", f"{near_duplicate_min:.0f}% – < {duplicate_min:.0f}%"),
                    ("Kemiripan Rendah*", f"{n_low} pasangan", f"Persentase < {near_duplicate_min:.0f}%"),
                ]
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            render_section_header_html(
                "compare",
                "Ringkasan 10 Pasangan Dokumen",
                f"Diurutkan dari kemiripan tertinggi • Aturan: {all_results[0].threshold_rule} • Dimensi: {bit_length}-bit • Mode: {SHINGLE_MODE_LABELS[shingle_mode]}",
            ),
            unsafe_allow_html=True,
        )
        sorted_all = sorted(
            all_results,
            key=lambda r: (-r.similarity_percent, r.doc_a.doc_id, r.doc_b.doc_id),
        )
        all_df = pd.DataFrame(
            [
                {
                    "Pasangan": f"{r.doc_a.doc_id} vs {r.doc_b.doc_id}",
                    "Dokumen A": r.doc_a.sumber,
                    "Dokumen B": r.doc_b.sumber,
                    "Kalimat (A/B)": f"{r.total_sentences_a} / {r.total_sentences_b}",
                    "Kandidat": r.candidate_pair_count,
                    "Cocok 1-ke-1": r.matched_pair_count,
                    "Tetangga Terurut": len(r.shift_sort_stage.sorted_cross_doc_adjacent_candidates),
                    "Kemiripan (%)": round(r.similarity_percent, 2),
                    "Kategori*": r.category,
                }
                for r in sorted_all
            ]
        )
        st.dataframe(
            all_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Kemiripan (%)": st.column_config.ProgressColumn(
                    "Kemiripan (%)",
                    format="%.2f%%",
                    min_value=0,
                    max_value=100,
                )
            },
        )

        st.markdown(
            render_section_header_html(
                "file",
                "Matriks Kemiripan (5 × 5)",
                "Pertemukan baris dan kolom dua dokumen untuk melihat persentase kemiripannya secara cepat.",
            ),
            unsafe_allow_html=True,
        )
        doc_labels = {d.doc_id: f"{d.doc_id} ({d.sumber})" for d in corpus_docs}
        matrix_num: Dict[str, Dict[str, float]] = {
            doc_labels[rd.doc_id]: {
                doc_labels[cd.doc_id]: (100.0 if rd.doc_id == cd.doc_id else 0.0)
                for cd in corpus_docs
            }
            for rd in corpus_docs
        }
        for r in all_results:
            la, lb = doc_labels[r.doc_a.doc_id], doc_labels[r.doc_b.doc_id]
            matrix_num[la][lb] = round(r.similarity_percent, 2)
            matrix_num[lb][la] = round(r.similarity_percent, 2)

        def _style_cell(val: float) -> str:
            if val >= duplicate_min:
                return f"background-color: {theme.success_soft}; color: {theme.success}; font-weight: 700;"
            if val >= near_duplicate_min:
                return f"background-color: {theme.warning_soft}; color: {theme.warning}; font-weight: 600;"
            if val > 0:
                return f"background-color: {theme.info_soft}; color: {theme.info};"
            return ""

        st.dataframe(
            pd.DataFrame(matrix_num).style.format("{:.2f}%").map(_style_cell),
            width="stretch",
        )
        st.caption(
            "*Batas kategori dapat disesuaikan di sidebar dan hasil ini menunjukkan kemiripan teks, bukan vonis plagiarisme."
        )

    # ==================================================================
    # TAB 3: DAFTAR KORPUS & INSPEKSI LANGKAH SIMHASH
    # ==================================================================
    with tab_korpus:
        fp_cache: Dict[str, List[SentenceFingerprint]] = {
            d.doc_id: build_document_fingerprints(
                d.doc_id,
                d.text,
                shingle_mode=shingle_mode,
                bit_length=bit_length,
            )
            for d in corpus_docs
        }

        st.markdown(
            render_section_header_html(
                "file",
                "Daftar 5 Dokumen Korpus",
                "File asli (dokumen1.txt–dokumen5.txt) tetap utuh. Hasil pemisahan metadata disimpan terpisah di folder korpus_bersih/.",
            ),
            unsafe_allow_html=True,
        )
        corpus_df = pd.DataFrame(
            [
                {
                    "ID": d.doc_id,
                    "Sumber": d.sumber,
                    "File Asli": d.filename,
                    "Judul Artikel": d.judul,
                    "Penulis": d.metadata.get("penulis") or "-",
                    "Tanggal": d.metadata.get("tanggal") or "-",
                    "Kalimat Isi": len(fp_cache[d.doc_id]),
                }
                for d in corpus_docs
            ]
        )
        st.dataframe(corpus_df, width="stretch", hide_index=True)

        with st.expander("Periksa Metadata & Bandingkan Teks Asli vs Teks Bersih"):
            view_doc_id = st.selectbox(
                "Pilih dokumen:",
                options=[d.doc_id for d in corpus_docs],
                format_func=lambda did: next(d.display_label for d in corpus_docs if d.doc_id == did),
                key="view_clean_doc",
            )
            chosen_doc = next(d for d in corpus_docs if d.doc_id == view_doc_id)
            meta = chosen_doc.metadata
            st.markdown(
                f"**Judul:** {meta.get('judul') or '-'}  \n"
                f"**Penulis:** {meta.get('penulis') or 'Tidak tercantum'}  •  "
                f"**Tanggal:** {meta.get('tanggal') or '-'}  •  "
                f"**URL:** {meta.get('url') or 'Tidak tercantum'}  \n"
                f"**Elemen non-isi yang dipisahkan:** "
                f"{', '.join(meta.get('elemen_non_isi_dipisahkan', [])) or 'Tidak ada'}"
            )
            col_raw, col_clean = st.columns(2)
            with col_raw:
                st.markdown("**Teks Asli (Tidak Diubah)**")
                st.text_area(
                    "Teks Asli",
                    value=str(meta.get("teks_asli", "")),
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )
            with col_clean:
                st.markdown("**Teks Bersih (`korpus_bersih/`)**")
                st.text_area(
                    "Teks Bersih",
                    value=chosen_doc.text,
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )

        with st.expander("Inspeksi Proses Simhash pada 1 Kalimat", expanded=True):
            ic1, ic2 = st.columns(2)
            with ic1:
                insp_doc_id = st.selectbox(
                    "Dokumen:",
                    options=[d.doc_id for d in corpus_docs],
                    format_func=lambda did: next(d.display_label for d in corpus_docs if d.doc_id == did),
                    key="insp_doc",
                )
            insp_fps = fp_cache[insp_doc_id]
            fps_by_id = {fp.sentence_id: fp for fp in insp_fps}
            with ic2:
                insp_sent_id = st.selectbox(
                    "Kalimat:",
                    options=list(fps_by_id.keys()),
                    format_func=lambda sid: (
                        f"{sid}: {fps_by_id[sid].original_text[:65]}..."
                        if sid in fps_by_id
                        else sid
                    ),
                    key="insp_sent",
                )
            sf = fps_by_id[insp_sent_id]
            st.markdown(f"**Normalisasi huruf kecil:** `{sf.normalized_text}`")

            st.markdown("**Shingles, Bobot TF, Hash Desimal & Hash Biner:**")
            token_df = pd.DataFrame(
                [
                    {
                        "Shingle / Token": td.token,
                        "Bobot TF": td.tf,
                        "Hash Desimal": str(td.hash_dec),
                        f"Hash SHA-256 ({sf.bit_length}-bit Biner)": td.hash_bin,
                    }
                    for td in sf.token_details
                ]
            )
            st.dataframe(token_df, width="stretch", hide_index=True, height=220)

            st.markdown(f"**Vektor Akumulasi `v` ({sf.bit_length} dimensi) → Bit Fingerprint:**")
            vec_df = pd.DataFrame(
                [
                    {
                        "Indeks Bit (i)": i,
                        "Nilai Vektor v[i]": val,
                        "Aturan Konversi": "> 0 → 1" if val > 0 else "<= 0 → 0",
                        "Bit Fingerprint": sf.fingerprint_bin[i],
                    }
                    for i, val in enumerate(sf.accumulation_vector)
                ]
            )
            st.dataframe(vec_df, width="stretch", hide_index=True, height=200)

            shifted_bin, shifted_dec = shift_right_bits(
                sf.fingerprint_dec,
                shift_bits=DEFAULT_SHIFT_BITS,
                bit_length=sf.bit_length,
                shift_mode=shift_mode,
            )
            st.success(
                f"**Fingerprint Asli ({sf.bit_length}-bit):** `{sf.fingerprint_bin}`  \n"
                f"**Desimal Asli:** `{sf.fingerprint_dec}`  \n"
                f"**Hasil 2 Shift Kanan (`2 >> B`, mode `{shift_mode}`):** `{shifted_bin}`  \n"
                f"**Desimal Terbarui (`2 >> B`):** `{shifted_dec}`"
            )

        with st.expander("Ringkasan Alur Algoritma Simhash"):
            st.markdown(
                """
                1. **Korpus mini 5 dokumen `.txt`:** `dokumen1.txt` s.d. `dokumen5.txt` (plus versi bersih terpisah di `korpus_bersih/`).
                2. **Normalisasi & Segmentasi ber-ID:** Lowercase tanpa stemming/stopword removal, segmentasi kalimat dengan ID `D1-K1`, dst.
                3. **Shingling, TF, Hash & Vektor `b` bit:** Mendukung Unigram dan Unigram + Bigram, bobot TF, hash deterministik SHA-256 `b` bit (32/64/128 bit), serta akumulasi vektor `+TF`/`-TF`.
                4. **Fingerprint & Jarak Hamming via XOR:** Konversi `<= 0 → 0` dan `> 0 → 1`, lalu hitung jarak Hamming melalui operasi XOR bit-demi-bit.
                5. **Operasi `2 >> B`, Sortir Desimal & Update Indeks:** Tersedia pada Tab 1 menu **Shift 2>>B & Sortir Indeks** (mendukung mode Rotasi Kanan 2-bit maupun Shift Logis `B >> 2`).
                6. **Aturan Ambang & Persentase Kemiripan:** Aturan ambang `< K` (plus opsi `<= K`) serta persentase kemiripan Sørensen-Dice berbasis pencocokan kalimat satu-ke-satu.
                """
            )


if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:
        print("\n" + "=" * 68)
        print("INFO: Aplikasi ini memakai antarmuka web Streamlit.")
        print("Jalankan perintah berikut di terminal / PowerShell:")
        print("\n    python -m streamlit run app.py\n")
        print("=" * 68 + "\n")
        sys.exit(0)
    main()
