# Laporan Evaluasi RAGAS

- Model sistem: `openai/gpt-oss-120b` | Judge: `qwen/qwen3.8-27b`
- Embedding: `BAAI/bge-m3` | Reranker: `BAAI/bge-reranker-v2-m3` | top_k=7
- Pertanyaan: 73 (dinilai RAGAS: 43, gagal pipeline: 29, tanpa konteks: 1)

## Ringkasan

| Metrik | Rata-rata | Median | NaN |
|---|---|---|---|
| faithfulness | 0.913 | 1.000 | 16 |
| context_precision | 0.757 | 1.000 | 35 |
| latency_s | 24.32 | 24.48 | 0 |

## Rata-rata per kategori (type)

| type | n | faithfulness | context_precision |
|---|---|---|---|
| article_lookup | 4 | 0.692 | nan |
| colloquial | 1 | 0.857 | 0.243 |
| factual | 8 | 0.937 | 0.905 |
| list | 8 | 0.914 | nan |
| multi_hop | 1 | nan | nan |
| numeric | 19 | 0.955 | 0.800 |
| procedural | 2 | 1.000 | nan |

## 5 pertanyaan dengan skor terendah

| id | type | faithfulness | context_precision | pertanyaan |
|---|---|---|---|---|
| B40 | article_lookup | 0.20 | NaN | Apa bunyi Pasal 42? |
| B04 | numeric | 1.00 | 0.00 | Semester antara maksimal berapa SKS dan berapa minggu lamanya? |
| B06 | colloquial | 0.86 | 0.24 | Kalau saya lupa isi FRS sampai batas waktu habis, status saya jadi apa? |
| B11 | numeric | 0.75 | NaN | Berapa IPK minimum dan nilai minimum mata kuliah untuk lulus program magister? |
| B34 | factual | 0.75 | NaN | Apa syarat karya ilmiah khusus untuk lulusan Magister Berbasis Riset (MBR)? |

## Tidak dinilai

| id | status |
|---|---|
| P04 | gagal |
| P05 | gagal |
| P06 | gagal |
| P07 | gagal |
| P08 | gagal |
| P09 | gagal |
| P10 | gagal |
| P11 | gagal |
| P12 | gagal |
| P13 | gagal |
| P14 | gagal |
| P15 | gagal |
| P16 | gagal |
| P17 | gagal |
| P18 | gagal |
| P19 | gagal |
| P20 | gagal |
| P21 | gagal |
| P22 | gagal |
| P23 | gagal |
| P24 | gagal |
| P25 | gagal |
| P26 | gagal |
| P27 | gagal |
| P28 | gagal |
| P29 | gagal |
| P30 | gagal |
| P31 | tanpa_konteks |
| P32 | gagal |
| P33 | gagal |
