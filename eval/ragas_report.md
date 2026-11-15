# Laporan Evaluasi RAGAS

- Model sistem: `openai/gpt-oss-120b` | Judge: `qwen/qwen3.8-27b`
- Embedding: `BAAI/bge-m3` | Reranker: `BAAI/bge-reranker-v2-m3` | top_k=7
- Pertanyaan: 3 (dinilai RAGAS: 3, gagal pipeline: 0, tanpa konteks: 0)

## Ringkasan

| Metrik | Rata-rata | Median | NaN |
|---|---|---|---|
| faithfulness | 0.889 | 1.000 | 0 |
| context_precision | 1.000 | 1.000 | 0 |
| latency_s | 11.06 | 10.13 | 0 |

## Rata-rata per kategori (type)

| type | n | faithfulness | context_precision |
|---|---|---|---|
| numeric | 3 | 0.889 | 1.000 |

## 5 pertanyaan dengan skor terendah

| id | type | faithfulness | context_precision | pertanyaan |
|---|---|---|---|---|
| B02 | numeric | 0.67 | 1.00 | 1 SKS itu setara berapa jam aktivitas mahasiswa? |
| B01 | numeric | 1.00 | 1.00 | Berapa beban belajar minimal untuk program sarjana, magister, dan doktor di ITB? |
| B03 | numeric | 1.00 | 1.00 | Berapa SKS normal per semester reguler dan berapa batas maksimum yang boleh diam |
