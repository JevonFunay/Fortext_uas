"""
Implementasi algoritma Simhash dari nol (tanpa library Simhash eksternal)
untuk Tugas A Forensic Text (IT9443).

Langkah yang diimplementasikan (mengikuti Subbab 1.3 Panduan Tugas A):
- Langkah 4  : Normalisasi huruf kecil (memanggil modul text_processing)
- Langkah 5  : Segmentasi dokumen menjadi kalimat & pemberian ID (D1-K1, D1-K2, dst.)
- Langkah 6  : Pembentukan shingle unigram (serta opsi unigram + bigram sesuai Langkah 9)
- Langkah 7  : Hash deterministik unik dalam desimal (SHA-256 dipotong b bit)
- Langkah 8  : Perhitungan frekuensi shingle (TF) sebagai bobot vektor
- Langkah 9  : Konversi hash menjadi representasi biner dengan dimensi b bit (baku: 64 bit)
- Langkah 10 : Pembentukan vektor akumulasi (+TF jika bit 1, -TF jika bit 0)
- Langkah 11 : Pembentukan fingerprint (komponen > 0 menjadi 1, <= 0 menjadi 0)
- Langkah 12 : Penyimpanan fingerprint & perhitungan jarak Hamming via operasi XOR
- Langkah 13 : Perhitungan jumlah bit 1 dari hasil XOR (fungsi bawaan Python)
- Langkah 14 : Operasi 2 shift ke kanan (2 >> B), update bilangan desimal, & hitung ulang Hamming
- Langkah 15 : Sortir nilai desimal kecil ke tinggi, update indeks, & hitung ulang Hamming
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from typing import Dict, List, Tuple

from text_processing import create_shingles, normalize_text, segment_sentences


BIT_LENGTH_DEFAULT = 64
DEFAULT_SHIFT_BITS = 2
SHIFT_MODE_CIRCULAR = "circular"
SHIFT_MODE_LOGICAL = "logical"
VALID_SHIFT_MODES = (SHIFT_MODE_CIRCULAR, SHIFT_MODE_LOGICAL)


def count_set_bits(value: int) -> int:
    """
    Langkah 13: Menghitung jumlah bit bernilai '1' pada integer non-negatif.
    Menggunakan `bin(value).count("1")` agar kompatibel di Python 3.8, 3.9,
    maupun 3.10+ (tidak bergantung pada `int.bit_count()`).
    """
    if value < 0:
        raise ValueError("Nilai integer untuk perhitungan bit harus non-negatif.")
    return bin(value).count("1")


@dataclass
class TokenHashDetail:
    """Rincian proses hashing satu token/shingle untuk keperluan inspeksi pembelajaran."""

    token: str
    tf: int
    hash_dec: int
    hash_bin: str


@dataclass
class SentenceFingerprint:
    """Representasi lengkap satu kalimat beserta hasil Simhash-nya (Langkah 11–12)."""

    sentence_id: str
    doc_id: str
    index: int
    original_text: str
    normalized_text: str
    shingle_mode: str
    shingles: List[str]
    tf_weights: Dict[str, int]
    token_details: List[TokenHashDetail]
    accumulation_vector: List[int]
    fingerprint_bin: str
    fingerprint_dec: int
    bit_length: int = BIT_LENGTH_DEFAULT
    has_tokens: bool = True


@dataclass
class ShiftedSentenceFingerprint:
    """
    Representasi fingerprint kalimat setelah Langkah 14 (operasi 2 shift ke kanan)
    dan Langkah 15 (sortir nilai desimal kecil ke tinggi + update indeks).
    """

    base: SentenceFingerprint
    shift_bits: int
    shift_mode: str
    shifted_bin: str
    shifted_dec: int
    sorted_index: int


def compute_tf(shingles: List[str]) -> Dict[str, int]:
    """
    Langkah 5: Menghitung frekuensi kemunculan (Term Frequency / TF) setiap token/shingle
    di dalam satu kalimat.
    """
    return dict(Counter(shingles))


def deterministic_hash_64bit(token: str, bit_length: int = BIT_LENGTH_DEFAULT) -> int:
    """
    Langkah 6: Menghasilkan hash deterministik menggunakan SHA-256 yang dipotong
    menjadi `bit_length` bit (baku: 64 bit).

    Mengapa tidak memakai hash() bawaan Python?
    Karena hash() bawaan Python menggunakan randomisasi seed (PYTHONHASHSEED) sehingga
    nilainya dapat berubah setiap kali proses Python dijalankan ulang.
    """
    if bit_length <= 0 or bit_length > 256:
        raise ValueError("bit_length harus berada pada rentang 1 sampai 256.")

    # Hitung digest SHA-256 penuh (256 bit / 32 byte) dalam encoding UTF-8.
    digest_bytes = hashlib.sha256(token.encode("utf-8")).digest()
    full_hash_int = int.from_bytes(digest_bytes, byteorder="big")

    # Ambil `bit_length` bit paling signifikan (untuk 64 bit = 8 byte pertama SHA-256).
    shift_amount = 256 - bit_length
    return full_hash_int >> shift_amount


def int_to_binary(value: int, bit_length: int = BIT_LENGTH_DEFAULT) -> str:
    """
    Langkah 7: Mengubah nilai integer menjadi string biner dengan panjang bit tetap
    (nol di depan tetap dipertahankan, misalnya selalu 64 karakter '0'/'1').
    """
    return format(value, f"0{bit_length}b")


def compute_accumulation_vector(
    tf_weights: Dict[str, int],
    bit_length: int = BIT_LENGTH_DEFAULT,
) -> Tuple[List[int], List[TokenHashDetail]]:
    """
    Langkah 7 & 8:
    - Ubah hash tiap token menjadi representasi biner sepanjang `bit_length` bit.
    - Bentuk vektor akumulasi sepanjang `bit_length`:
      * Jika bit ke-i bernilai '1', tambahkan bobot TF token tersebut (+TF).
      * Jika bit ke-i bernilai '0', kurangkan bobot TF token tersebut (-TF).
    """
    vector = [0] * bit_length
    token_details: List[TokenHashDetail] = []

    for token, tf in tf_weights.items():
        hash_dec = deterministic_hash_64bit(token, bit_length=bit_length)
        hash_bin = int_to_binary(hash_dec, bit_length=bit_length)
        token_details.append(
            TokenHashDetail(token=token, tf=tf, hash_dec=hash_dec, hash_bin=hash_bin)
        )

        # Akumulasi bobot TF pada setiap posisi bit (indeks 0 = MSB, indeks 63 = LSB).
        for idx, bit_char in enumerate(hash_bin):
            if bit_char == "1":
                vector[idx] += tf
            else:
                vector[idx] -= tf

    return vector, token_details


def vector_to_fingerprint(vector: List[int]) -> Tuple[str, int]:
    """
    Langkah 9:
    Membentuk fingerprint kalimat dari vektor akumulasi:
    - Komponen positif (> 0) -> bit '1'
    - Komponen nol atau negatif (<= 0) -> bit '0'

    Mengembalikan tuple (fingerprint_biner, fingerprint_desimal).
    """
    bits = ["1" if val > 0 else "0" for val in vector]
    fingerprint_bin = "".join(bits)
    fingerprint_dec = int(fingerprint_bin, 2) if fingerprint_bin else 0
    return fingerprint_bin, fingerprint_dec


def compute_sentence_simhash(
    sentence_id: str,
    doc_id: str,
    index: int,
    original_text: str,
    shingle_mode: str = "unigram",
    bit_length: int = BIT_LENGTH_DEFAULT,
) -> SentenceFingerprint:
    """
    Menjalankan seluruh tahapan Simhash (Langkah 1, 4–10) untuk satu kalimat
    dan menyimpan fingerprint beserta ID dan teks kalimatnya.
    """
    # Langkah 1: normalisasi huruf kecil.
    normalized = normalize_text(original_text)

    # Langkah 4: bentuk shingle (unigram atau unigram + bigram).
    shingles = create_shingles(normalized, mode=shingle_mode)

    # Langkah 5: hitung frekuensi token/shingle (TF).
    tf_weights = compute_tf(shingles)

    # Langkah 6–8: hash deterministik 64-bit, konversi biner, dan vektor akumulasi.
    vector, token_details = compute_accumulation_vector(tf_weights, bit_length=bit_length)

    # Langkah 9: konversi vektor akumulasi menjadi fingerprint biner dan desimal.
    fingerprint_bin, fingerprint_dec = vector_to_fingerprint(vector)

    # Langkah 10: simpan hasil lengkap beserta ID dan teks kalimat.
    return SentenceFingerprint(
        sentence_id=sentence_id,
        doc_id=doc_id,
        index=index,
        original_text=original_text,
        normalized_text=normalized,
        shingle_mode=shingle_mode,
        shingles=shingles,
        tf_weights=tf_weights,
        token_details=token_details,
        accumulation_vector=vector,
        fingerprint_bin=fingerprint_bin,
        fingerprint_dec=fingerprint_dec,
        bit_length=bit_length,
        has_tokens=len(shingles) > 0,
    )


def build_document_fingerprints(
    doc_id: str,
    document_text: str,
    shingle_mode: str = "unigram",
    bit_length: int = BIT_LENGTH_DEFAULT,
) -> List[SentenceFingerprint]:
    """
    Menjalankan Langkah 2–10 untuk satu dokumen utuh:
    segmentasi kalimat, pemberian ID (mis. D1-K1, D1-K2), dan perhitungan Simhash.
    """
    sentences = segment_sentences(document_text)
    results: List[SentenceFingerprint] = []

    for idx, sentence_text in enumerate(sentences, start=1):
        sentence_id = f"{doc_id}-K{idx}"
        fp = compute_sentence_simhash(
            sentence_id=sentence_id,
            doc_id=doc_id,
            index=idx,
            original_text=sentence_text,
            shingle_mode=shingle_mode,
            bit_length=bit_length,
        )
        results.append(fp)

    return results


def compute_hamming_details(
    fp_a: int,
    fp_b: int,
    bit_length: int = BIT_LENGTH_DEFAULT,
) -> Tuple[int, int, str]:
    """
    Langkah 12 & 13: Menghitung jarak Hamming antara dua fingerprint menggunakan:
    1. Operasi XOR bit-demi-bit (`fp_a ^ fp_b`) -> bit bernilai 1 jika kedua bit berbeda.
    2. Menghitung jumlah bit '1' pada hasil XOR (kompatibel Python 3.8+).

    Mengembalikan tuple (jarak_hamming, nilai_xor_desimal, string_xor_biner).
    """
    xor_val = fp_a ^ fp_b
    xor_bin = int_to_binary(xor_val, bit_length=bit_length)
    distance = count_set_bits(xor_val)
    return distance, xor_val, xor_bin


def hamming_distance(fp_a: int, fp_b: int) -> int:
    """Fungsi ringkas untuk menghitung jarak Hamming dua fingerprint integer."""
    return count_set_bits(fp_a ^ fp_b)


def shift_right_bits(
    fingerprint_dec: int,
    shift_bits: int = DEFAULT_SHIFT_BITS,
    bit_length: int = BIT_LENGTH_DEFAULT,
    shift_mode: str = SHIFT_MODE_CIRCULAR,
) -> Tuple[str, int]:
    """
    Langkah 14: Melakukan operasi shift ke kanan sebanyak `shift_bits` (baku: 2 bit,
    sesuai notasi panduan `2 >> B`) lalu memperbarui representasi biner dan desimalnya.

    Mode yang didukung:
    - "circular" (baku, standar tabel terurut Simhash Manku/Charikar):
      rotasi bit ke kanan sebesar `shift_bits` — bit paling kanan berpindah ke paling kiri
      sehingga seluruh `bit_length` bit tetap utuh dan nilai desimal berubah untuk keperluan
      pengurutan tabel (Langkah 15).
    - "logical" (shift kanan logis `B >> shift_bits`):
      menggeser bit ke kanan dan mengisi bit paling kiri dengan '0' (2 LSB terbuang),
      sehingga nilai desimal menjadi `fingerprint_dec // (2 ** shift_bits)`.

    Mengembalikan tuple (shifted_bin, shifted_dec).
    """
    if bit_length <= 0 or bit_length > 256:
        raise ValueError("bit_length harus berada pada rentang 1 sampai 256.")
    if shift_bits < 0 or shift_bits > bit_length:
        raise ValueError(f"shift_bits harus berada pada rentang 0 sampai {bit_length}.")
    if shift_mode not in VALID_SHIFT_MODES:
        raise ValueError(
            f"shift_mode tidak dikenal: {shift_mode!r}. Gunakan salah satu dari {VALID_SHIFT_MODES}."
        )

    mask = (1 << bit_length) - 1
    val = fingerprint_dec & mask

    if shift_bits == 0:
        shifted_dec = val
    elif shift_mode == SHIFT_MODE_CIRCULAR:
        eff_shift = shift_bits % bit_length
        if eff_shift == 0:
            shifted_dec = val
        else:
            low_bits = val & ((1 << eff_shift) - 1)
            shifted_dec = ((val >> eff_shift) | (low_bits << (bit_length - eff_shift))) & mask
    else:
        shifted_dec = val >> shift_bits

    shifted_bin = int_to_binary(shifted_dec, bit_length=bit_length)
    return shifted_bin, shifted_dec


def apply_right_shift(
    sentences: List[SentenceFingerprint],
    shift_bits: int = DEFAULT_SHIFT_BITS,
    shift_mode: str = SHIFT_MODE_CIRCULAR,
) -> List[ShiftedSentenceFingerprint]:
    """
    Langkah 14: Menerapkan operasi 2 shift ke kanan (`2 >> B`) dan memperbarui nilai
    desimal pada seluruh fingerprint kalimat dalam satu daftar.
    """
    shifted_list: List[ShiftedSentenceFingerprint] = []
    for sent in sentences:
        shifted_bin, shifted_dec = shift_right_bits(
            fingerprint_dec=sent.fingerprint_dec,
            shift_bits=shift_bits,
            bit_length=sent.bit_length,
            shift_mode=shift_mode,
        )
        shifted_list.append(
            ShiftedSentenceFingerprint(
                base=sent,
                shift_bits=shift_bits,
                shift_mode=shift_mode,
                shifted_bin=shifted_bin,
                shifted_dec=shifted_dec,
                sorted_index=sent.index,
            )
        )
    return shifted_list


def sort_and_reindex_fingerprints(
    shifted_sentences: List[ShiftedSentenceFingerprint],
) -> List[ShiftedSentenceFingerprint]:
    """
    Langkah 15: Mengurutkan fingerprint berdasarkan nilai desimal hasil shift dari kecil
    ke tinggi (ascending), lalu memperbarui indeks (1, 2, ..., N) sesuai urutan baru.
    """
    ordered = sorted(
        shifted_sentences,
        key=lambda item: (item.shifted_dec, item.base.doc_id, item.base.index),
    )
    reindexed: List[ShiftedSentenceFingerprint] = []
    for new_idx, item in enumerate(ordered, start=1):
        reindexed.append(
            ShiftedSentenceFingerprint(
                base=item.base,
                shift_bits=item.shift_bits,
                shift_mode=item.shift_mode,
                shifted_bin=item.shifted_bin,
                shifted_dec=item.shifted_dec,
                sorted_index=new_idx,
            )
        )
    return reindexed
