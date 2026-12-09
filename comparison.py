"""
Modul perbandingan dokumen berbasis Simhash per kalimat untuk Tugas A Forensic Text (IT9443).

Mencakup:
- Langkah 12–13 : Membandingkan setiap kalimat Dokumen A dengan Dokumen B dan menghitung
                  jarak Hamming via XOR serta jumlah bit '1'.
- Langkah 14    : Menerapkan operasi 2 shift ke kanan (`2 >> B`), memperbarui nilai desimal,
                  dan menghitung kembali jarak Hamming.
- Langkah 15    : Menyortir nilai desimal dari kecil ke tinggi, memperbarui indeks, lalu
                  menghitung kembali jarak Hamming (baik tetangga berdekatan pada tabel
                  terurut maupun seluruh pasangan Dok A x Dok B dengan indeks terbarui).
- Langkah 16    : Menandai pasangan mirip berdasarkan aturan ambang (`< K` sesuai panduan PDF,
                  serta opsi inklusif `<= K`).
- Langkah 17    : Bonus persentase kemiripan berbasis pencocokan kalimat satu-ke-satu
                  (Sørensen-Dice), cakupan dokumen A & B, klasifikasi kategori, dan
                  perbandingan seluruh 10 pasangan unik korpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional

from simhash_core import (
    BIT_LENGTH_DEFAULT,
    DEFAULT_SHIFT_BITS,
    SHIFT_MODE_CIRCULAR,
    SentenceFingerprint,
    ShiftedSentenceFingerprint,
    apply_right_shift,
    build_document_fingerprints,
    compute_hamming_details,
    sort_and_reindex_fingerprints,
)


# Nilai default ambang sesuai Langkah 16 PDF ("kurang dari nilai ambang": < 4 => jarak 0, 1, 2, 3).
DEFAULT_THRESHOLD_OPERATOR = "<"
DEFAULT_THRESHOLD = 4
VALID_THRESHOLD_OPERATORS = ("<", "<=")

# Batas kategori default (pilihan implementasi, dapat diubah di antarmuka).
DEFAULT_DUPLICATE_MIN_PERCENT = 80.0
DEFAULT_NEAR_DUPLICATE_MIN_PERCENT = 30.0


@dataclass
class CorpusDocument:
    """Representasi satu dokumen korpus yang siap dibandingkan."""

    doc_id: str
    filename: str
    sumber: str
    judul: str
    text: str
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def display_label(self) -> str:
        """Label ringkas untuk ditampilkan di antarmuka."""
        return f"{self.doc_id} — {self.sumber} ({self.filename})"


@dataclass
class SentencePairComparison:
    """Hasil perbandingan satu pasang kalimat antara Dokumen A dan Dokumen B (Langkah 12–13)."""

    sentence_a: SentenceFingerprint
    sentence_b: SentenceFingerprint
    hamming_distance: int
    xor_value: int
    xor_bin: str
    is_candidate: bool
    is_matched_one_to_one: bool = False


@dataclass
class ShiftedPairComparison:
    """Hasil perhitungan ulang jarak Hamming pasangan kalimat setelah Langkah 14 atau 15."""

    sentence_a: ShiftedSentenceFingerprint
    sentence_b: ShiftedSentenceFingerprint
    hamming_distance: int
    xor_value: int
    xor_bin: str
    is_candidate: bool
    is_matched_one_to_one: bool = False


@dataclass
class CombinedSortedEntry:
    """Satu baris pada tabel gabungan Dok A + Dok B setelah disortir desimal (Langkah 15)."""

    combined_index: int
    side: str  # "A" atau "B"
    shifted: ShiftedSentenceFingerprint


@dataclass
class SortedAdjacentComparison:
    """Perbandingan jarak Hamming dua baris berdekatan pada tabel gabungan terurut (Langkah 15)."""

    entry_prev: CombinedSortedEntry
    entry_curr: CombinedSortedEntry
    hamming_distance: int
    xor_value: int
    xor_bin: str
    is_cross_document: bool
    is_candidate: bool


@dataclass
class ShiftAndSortStageResult:
    """Hasil lengkap Langkah 14 (2 >> B) dan Langkah 15 (sortir desimal + update indeks)."""

    shift_bits: int
    shift_mode: str
    shifted_a: List[ShiftedSentenceFingerprint]
    shifted_b: List[ShiftedSentenceFingerprint]
    shifted_candidate_pairs: List[ShiftedPairComparison]
    shifted_matched_pairs: List[ShiftedPairComparison]
    shifted_similarity_percent: float
    sorted_a: List[ShiftedSentenceFingerprint]
    sorted_b: List[ShiftedSentenceFingerprint]
    combined_sorted: List[CombinedSortedEntry]
    sorted_adjacent_pairs: List[SortedAdjacentComparison]
    sorted_cross_doc_adjacent_candidates: List[SortedAdjacentComparison]
    sorted_all_candidate_pairs: List[ShiftedPairComparison]
    sorted_matched_pairs: List[ShiftedPairComparison]
    sorted_similarity_percent: float


@dataclass
class DocumentComparisonResult:
    """Ringkasan dan detail lengkap perbandingan dua dokumen (Langkah 12–17)."""

    doc_a: CorpusDocument
    doc_b: CorpusDocument
    threshold: int
    threshold_operator: str
    threshold_rule: str
    shingle_mode: str
    bit_length: int
    sentences_a: List[SentenceFingerprint]
    sentences_b: List[SentenceFingerprint]
    total_sentences_a: int
    total_sentences_b: int
    total_pairs_evaluated: int
    candidate_pairs: List[SentencePairComparison]
    matched_pairs: List[SentencePairComparison]
    candidate_pair_count: int
    matched_pair_count: int
    similarity_percent: float
    coverage_a_percent: float
    coverage_b_percent: float
    category: str
    duplicate_min_percent: float
    near_duplicate_min_percent: float
    is_same_document: bool
    is_empty_comparison: bool
    shift_sort_stage: ShiftAndSortStageResult
    notice: str = ""


def passes_threshold(distance: int, threshold: int, operator: str = DEFAULT_THRESHOLD_OPERATOR) -> bool:
    """
    Langkah 16: Memeriksa apakah jarak Hamming memenuhi aturan ambang.
    - "<"  (baku, sesuai redaksi PDF "kurang dari nilai ambang"): distance < threshold
    - "<=" (opsi inklusif): distance <= threshold
    """
    if operator == "<":
        return distance < threshold
    if operator == "<=":
        return distance <= threshold
    raise ValueError(
        f"Operator ambang tidak dikenal: {operator!r}. Gunakan '<' atau '<='."
    )


def classify_similarity(
    similarity_percent: float,
    duplicate_min_percent: float = DEFAULT_DUPLICATE_MIN_PERCENT,
    near_duplicate_min_percent: float = DEFAULT_NEAR_DUPLICATE_MIN_PERCENT,
    is_empty: bool = False,
) -> str:
    """
    Mengelompokkan persentase kemiripan ke dalam label interpretatif:
    - 'Duplikat'         : persentase >= duplicate_min_percent
    - 'Hampir Duplikat'  : near_duplicate_min_percent <= persentase < duplicate_min_percent
    - 'Kemiripan Rendah' : persentase < near_duplicate_min_percent

    Catatan: Batas kategori ini dapat disesuaikan di antarmuka dan bukan vonis plagiarisme.
    """
    if is_empty:
        return "Tidak Dapat Dihitung (Dokumen Kosong)"
    if similarity_percent >= duplicate_min_percent:
        return "Duplikat"
    if similarity_percent >= near_duplicate_min_percent:
        return "Hampir Duplikat"
    return "Kemiripan Rendah"


def match_one_to_one(
    candidate_pairs: List[SentencePairComparison],
) -> List[SentencePairComparison]:
    """
    Melakukan pencocokan kalimat satu-ke-satu (one-to-one) secara greedy berdasarkan
    jarak Hamming terkecil terlebih dahulu.

    Tujuan:
    - Mencegah satu kalimat di Dokumen A dihitung berulang kali karena mirip dengan
      beberapa kalimat sekaligus di Dokumen B (dan sebaliknya).
    - Pasangan dengan jarak Hamming paling kecil (paling mirip, misalnya 0) selalu
      diprioritaskan lebih dahulu.
    - Urutan pengikatan deterministik: (hamming_distance, indeks_A, indeks_B).
    """
    sorted_candidates = sorted(
        candidate_pairs,
        key=lambda p: (p.hamming_distance, p.sentence_a.index, p.sentence_b.index),
    )

    used_a = set()
    used_b = set()
    matched: List[SentencePairComparison] = []

    for pair in sorted_candidates:
        pair.is_matched_one_to_one = False

    for pair in sorted_candidates:
        id_a = pair.sentence_a.sentence_id
        id_b = pair.sentence_b.sentence_id
        if id_a not in used_a and id_b not in used_b:
            pair.is_matched_one_to_one = True
            used_a.add(id_a)
            used_b.add(id_b)
            matched.append(pair)

    return matched


def _match_shifted_one_to_one(
    candidate_pairs: List[ShiftedPairComparison],
) -> List[ShiftedPairComparison]:
    """Pencocokan satu-ke-satu (greedy) untuk daftar pasangan hasil Langkah 14 atau 15."""
    sorted_candidates = sorted(
        candidate_pairs,
        key=lambda p: (p.hamming_distance, p.sentence_a.sorted_index, p.sentence_b.sorted_index),
    )

    used_a = set()
    used_b = set()
    matched: List[ShiftedPairComparison] = []

    for pair in sorted_candidates:
        pair.is_matched_one_to_one = False

    for pair in sorted_candidates:
        id_a = pair.sentence_a.base.sentence_id
        id_b = pair.sentence_b.base.sentence_id
        if id_a not in used_a and id_b not in used_b:
            pair.is_matched_one_to_one = True
            used_a.add(id_a)
            used_b.add(id_b)
            matched.append(pair)

    return matched


def _compute_shifted_pairs(
    list_a: List[ShiftedSentenceFingerprint],
    list_b: List[ShiftedSentenceFingerprint],
    threshold: int,
    threshold_operator: str,
    bit_length: int,
) -> List[ShiftedPairComparison]:
    """Menghitung jarak Hamming semua pasangan (A_i, B_j) dari fingerprint hasil shift."""
    pairs: List[ShiftedPairComparison] = []
    for sa in list_a:
        for sb in list_b:
            dist, xor_val, xor_bin = compute_hamming_details(
                sa.shifted_dec,
                sb.shifted_dec,
                bit_length=bit_length,
            )
            if passes_threshold(dist, threshold, threshold_operator):
                pairs.append(
                    ShiftedPairComparison(
                        sentence_a=sa,
                        sentence_b=sb,
                        hamming_distance=dist,
                        xor_value=xor_val,
                        xor_bin=xor_bin,
                        is_candidate=True,
                        is_matched_one_to_one=False,
                    )
                )
    pairs.sort(
        key=lambda p: (p.hamming_distance, p.sentence_a.sorted_index, p.sentence_b.sorted_index)
    )
    return pairs


def compute_shift_and_sort_stage(
    sentences_a: List[SentenceFingerprint],
    sentences_b: List[SentenceFingerprint],
    threshold: int = DEFAULT_THRESHOLD,
    threshold_operator: str = DEFAULT_THRESHOLD_OPERATOR,
    bit_length: int = BIT_LENGTH_DEFAULT,
    shift_bits: int = DEFAULT_SHIFT_BITS,
    shift_mode: str = SHIFT_MODE_CIRCULAR,
) -> ShiftAndSortStageResult:
    """
    Menjalankan Langkah 14 dan Langkah 15 panduan Tugas A secara eksplisit:

    - Langkah 14 (`2 >> B`): menggeser fingerprint kanan 2 bit, memperbarui nilai desimal,
      lalu menghitung kembali jarak Hamming seluruh pasangan Dok A x Dok B.
    - Langkah 15 (Sortir Desimal & Update Indeks): mengurutkan nilai desimal dari kecil
      ke tinggi, memperbarui indeks (1..N untuk masing-masing dokumen dan 1..(N_A+N_B)
      untuk tabel gabungan), lalu menghitung kembali jarak Hamming:
      (a) antar tetangga berdekatan di tabel gabungan terurut (metode pencarian tabel Simhash),
      (b) seluruh pasangan Dok A x Dok B dengan indeks terbarui.
    """
    n_a = len(sentences_a)
    n_b = len(sentences_b)
    is_empty = n_a == 0 or n_b == 0

    # Langkah 14: 2 shift ke kanan + update nilai desimal.
    shifted_a = apply_right_shift(sentences_a, shift_bits=shift_bits, shift_mode=shift_mode)
    shifted_b = apply_right_shift(sentences_b, shift_bits=shift_bits, shift_mode=shift_mode)

    shifted_candidates = (
        []
        if is_empty
        else _compute_shifted_pairs(
            shifted_a, shifted_b, threshold, threshold_operator, bit_length
        )
    )
    shifted_matched = _match_shifted_one_to_one(shifted_candidates)
    shifted_sim = 0.0 if is_empty else (2.0 * len(shifted_matched) / (n_a + n_b)) * 100.0

    # Langkah 15: sortir nilai desimal kecil -> tinggi dan update indeks.
    sorted_a = sort_and_reindex_fingerprints(shifted_a)
    sorted_b = sort_and_reindex_fingerprints(shifted_b)

    # Tabel gabungan A + B disortir menurut nilai desimal terbarui dari kecil ke tinggi.
    raw_combined = [("A", item) for item in sorted_a] + [("B", item) for item in sorted_b]
    raw_combined.sort(key=lambda pair: (pair[1].shifted_dec, pair[0], pair[1].base.index))
    combined_sorted = [
        CombinedSortedEntry(combined_index=idx, side=side, shifted=item)
        for idx, (side, item) in enumerate(raw_combined, start=1)
    ]

    # Hitung ulang jarak Hamming antar entri berdekatan pada tabel gabungan terurut.
    sorted_adjacent_pairs: List[SortedAdjacentComparison] = []
    for i in range(len(combined_sorted) - 1):
        prev_entry = combined_sorted[i]
        curr_entry = combined_sorted[i + 1]
        dist, xor_val, xor_bin = compute_hamming_details(
            prev_entry.shifted.shifted_dec,
            curr_entry.shifted.shifted_dec,
            bit_length=bit_length,
        )
        is_cross = prev_entry.side != curr_entry.side
        is_cand = passes_threshold(dist, threshold, threshold_operator)
        sorted_adjacent_pairs.append(
            SortedAdjacentComparison(
                entry_prev=prev_entry,
                entry_curr=curr_entry,
                hamming_distance=dist,
                xor_value=xor_val,
                xor_bin=xor_bin,
                is_cross_document=is_cross,
                is_candidate=is_cand,
            )
        )

    sorted_cross_doc_adjacent_candidates = [
        p for p in sorted_adjacent_pairs if p.is_cross_document and p.is_candidate
    ]

    # Hitung ulang jarak Hamming seluruh pasangan Dok A x Dok B dengan indeks hasil sortir.
    sorted_all_candidates = (
        []
        if is_empty
        else _compute_shifted_pairs(
            sorted_a, sorted_b, threshold, threshold_operator, bit_length
        )
    )
    sorted_matched = _match_shifted_one_to_one(sorted_all_candidates)
    sorted_sim = 0.0 if is_empty else (2.0 * len(sorted_matched) / (n_a + n_b)) * 100.0

    return ShiftAndSortStageResult(
        shift_bits=shift_bits,
        shift_mode=shift_mode,
        shifted_a=shifted_a,
        shifted_b=shifted_b,
        shifted_candidate_pairs=shifted_candidates,
        shifted_matched_pairs=shifted_matched,
        shifted_similarity_percent=shifted_sim,
        sorted_a=sorted_a,
        sorted_b=sorted_b,
        combined_sorted=combined_sorted,
        sorted_adjacent_pairs=sorted_adjacent_pairs,
        sorted_cross_doc_adjacent_candidates=sorted_cross_doc_adjacent_candidates,
        sorted_all_candidate_pairs=sorted_all_candidates,
        sorted_matched_pairs=sorted_matched,
        sorted_similarity_percent=sorted_sim,
    )


def compare_documents(
    doc_a: CorpusDocument,
    doc_b: CorpusDocument,
    threshold: int = DEFAULT_THRESHOLD,
    shingle_mode: str = "unigram",
    bit_length: int = BIT_LENGTH_DEFAULT,
    duplicate_min_percent: float = DEFAULT_DUPLICATE_MIN_PERCENT,
    near_duplicate_min_percent: float = DEFAULT_NEAR_DUPLICATE_MIN_PERCENT,
    precomputed_a: Optional[List[SentenceFingerprint]] = None,
    precomputed_b: Optional[List[SentenceFingerprint]] = None,
    threshold_operator: str = DEFAULT_THRESHOLD_OPERATOR,
    shift_bits: int = DEFAULT_SHIFT_BITS,
    shift_mode: str = SHIFT_MODE_CIRCULAR,
) -> DocumentComparisonResult:
    """
    Membandingkan Dokumen A dan Dokumen B berdasarkan Simhash setiap kalimatnya
    sekaligus menjalankan Langkah 14 (2 >> B) dan Langkah 15 (sortir desimal & update indeks).

    Aturan ambang (Langkah 16):
    - Baku (`threshold_operator="<"`): pasangan kandidat apabila `jarak_hamming < threshold`.
    - Opsi inklusif (`threshold_operator="<="`): `jarak_hamming <= threshold`.

    Rumus persentase kemiripan utama (Langkah 17 / Bonus — Sørensen-Dice berbasis kalimat 1-ke-1):
        Persentase Kemiripan = (2 * M) / (N_A + N_B) * 100%
    """
    if threshold < 0 or threshold > bit_length:
        raise ValueError(f"Ambang jarak Hamming harus berada pada rentang 0 sampai {bit_length}.")
    if threshold_operator not in VALID_THRESHOLD_OPERATORS:
        raise ValueError(
            f"Operator ambang tidak dikenal: {threshold_operator!r}. Gunakan '<' atau '<='."
        )

    sentences_a = (
        precomputed_a
        if precomputed_a is not None
        else build_document_fingerprints(
            doc_id=doc_a.doc_id,
            document_text=doc_a.text,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
        )
    )
    sentences_b = (
        precomputed_b
        if precomputed_b is not None
        else build_document_fingerprints(
            doc_id=doc_b.doc_id,
            document_text=doc_b.text,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
        )
    )

    n_a = len(sentences_a)
    n_b = len(sentences_b)
    is_same_document = doc_a.doc_id == doc_b.doc_id
    is_empty = n_a == 0 or n_b == 0
    threshold_rule = f"Jarak Hamming {threshold_operator} {threshold}"

    notices: List[str] = []
    if is_empty:
        if n_a == 0 and n_b == 0:
            notices.append("Kedua dokumen kosong (0 kalimat), sehingga kemiripan tidak dapat dihitung.")
        elif n_a == 0:
            notices.append(f"Dokumen A ({doc_a.doc_id}) kosong (0 kalimat), sehingga kemiripan tidak dapat dihitung.")
        else:
            notices.append(f"Dokumen B ({doc_b.doc_id}) kosong (0 kalimat), sehingga kemiripan tidak dapat dihitung.")
    if is_same_document:
        notices.append(
            f"Anda membandingkan dokumen yang sama ({doc_a.doc_id} dengan {doc_b.doc_id}). "
            "Setiap kalimat identik dengan dirinya sendiri (jarak Hamming = 0)."
        )

    candidate_pairs: List[SentencePairComparison] = []
    total_pairs_evaluated = n_a * n_b

    # Langkah 12–13 & 16: bandingkan semua pasangan kalimat (A_i, B_j) via XOR.
    if not is_empty:
        for sent_a in sentences_a:
            for sent_b in sentences_b:
                dist, xor_val, xor_bin = compute_hamming_details(
                    sent_a.fingerprint_dec,
                    sent_b.fingerprint_dec,
                    bit_length=bit_length,
                )
                if passes_threshold(dist, threshold, threshold_operator):
                    candidate_pairs.append(
                        SentencePairComparison(
                            sentence_a=sent_a,
                            sentence_b=sent_b,
                            hamming_distance=dist,
                            xor_value=xor_val,
                            xor_bin=xor_bin,
                            is_candidate=True,
                            is_matched_one_to_one=False,
                        )
                    )

    candidate_pairs.sort(
        key=lambda p: (p.hamming_distance, p.sentence_a.index, p.sentence_b.index)
    )

    # Langkah 17 (Bonus): pencocokan satu-ke-satu untuk mencegah penghitungan kalimat berulang.
    matched_pairs = match_one_to_one(candidate_pairs)
    m_matched = len(matched_pairs)

    if is_empty:
        similarity_percent = 0.0
        coverage_a = 0.0
        coverage_b = 0.0
    else:
        similarity_percent = (2.0 * m_matched / (n_a + n_b)) * 100.0
        coverage_a = (m_matched / n_a) * 100.0
        coverage_b = (m_matched / n_b) * 100.0

    category = classify_similarity(
        similarity_percent=similarity_percent,
        duplicate_min_percent=duplicate_min_percent,
        near_duplicate_min_percent=near_duplicate_min_percent,
        is_empty=is_empty,
    )

    # Langkah 14 & 15: operasi 2 shift ke kanan, sortir desimal, update indeks, hitung ulang Hamming.
    shift_sort_stage = compute_shift_and_sort_stage(
        sentences_a=sentences_a,
        sentences_b=sentences_b,
        threshold=threshold,
        threshold_operator=threshold_operator,
        bit_length=bit_length,
        shift_bits=shift_bits,
        shift_mode=shift_mode,
    )

    return DocumentComparisonResult(
        doc_a=doc_a,
        doc_b=doc_b,
        threshold=threshold,
        threshold_operator=threshold_operator,
        threshold_rule=threshold_rule,
        shingle_mode=shingle_mode,
        bit_length=bit_length,
        sentences_a=sentences_a,
        sentences_b=sentences_b,
        total_sentences_a=n_a,
        total_sentences_b=n_b,
        total_pairs_evaluated=total_pairs_evaluated,
        candidate_pairs=candidate_pairs,
        matched_pairs=matched_pairs,
        candidate_pair_count=len(candidate_pairs),
        matched_pair_count=m_matched,
        similarity_percent=similarity_percent,
        coverage_a_percent=coverage_a,
        coverage_b_percent=coverage_b,
        category=category,
        duplicate_min_percent=duplicate_min_percent,
        near_duplicate_min_percent=near_duplicate_min_percent,
        is_same_document=is_same_document,
        is_empty_comparison=is_empty,
        shift_sort_stage=shift_sort_stage,
        notice=" ".join(notices),
    )


def compare_all_document_pairs(
    documents: List[CorpusDocument],
    threshold: int = DEFAULT_THRESHOLD,
    shingle_mode: str = "unigram",
    bit_length: int = BIT_LENGTH_DEFAULT,
    duplicate_min_percent: float = DEFAULT_DUPLICATE_MIN_PERCENT,
    near_duplicate_min_percent: float = DEFAULT_NEAR_DUPLICATE_MIN_PERCENT,
    threshold_operator: str = DEFAULT_THRESHOLD_OPERATOR,
    shift_bits: int = DEFAULT_SHIFT_BITS,
    shift_mode: str = SHIFT_MODE_CIRCULAR,
) -> List[DocumentComparisonResult]:
    """
    Membandingkan seluruh pasangan dokumen unik dalam korpus.
    Untuk 5 dokumen, menghasilkan C(5, 2) = 10 pasangan unik.
    """
    fingerprint_cache: Dict[str, List[SentenceFingerprint]] = {
        doc.doc_id: build_document_fingerprints(
            doc_id=doc.doc_id,
            document_text=doc.text,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
        )
        for doc in documents
    }

    results: List[DocumentComparisonResult] = []
    for doc_a, doc_b in combinations(documents, 2):
        res = compare_documents(
            doc_a=doc_a,
            doc_b=doc_b,
            threshold=threshold,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
            duplicate_min_percent=duplicate_min_percent,
            near_duplicate_min_percent=near_duplicate_min_percent,
            precomputed_a=fingerprint_cache[doc_a.doc_id],
            precomputed_b=fingerprint_cache[doc_b.doc_id],
            threshold_operator=threshold_operator,
            shift_bits=shift_bits,
            shift_mode=shift_mode,
        )
        results.append(res)

    return results
