# Ollama LLM Benchmark

File chính: [ollama_benchmark.py](d:\Project\Python\llm-benchmark\ollama_benchmark.py)  
Output mẫu: [benchmark_report.json](d:\Project\Python\llm-benchmark\benchmark_report.json)

## 1. Mục tiêu benchmark

Script đo 4 nhóm:

1. Hiệu năng sinh token (`tokens/giây`)
2. Độ mượt khi stream text (jitter/gap giữa các chunk)
3. Chất lượng trả lời cơ bản (fact check đơn giản bằng keyword)
4. Xu hướng ảo giác (có biết nói "không biết" khi thiếu thông tin hay không)

## 2. Cách chạy

```bash
python -B ollama_benchmark.py --model llama3.1:8b
```

Tùy chọn thường dùng:

```bash
python -B ollama_benchmark.py \
  --host http://localhost:11434 \
  --model qwen2.5:7b \
  --runs 5 \
  --temperature 0.2 \
  --num-predict 256 \
  --output benchmark_report.json
```

## 3. Script đo những chỉ số nào

Trong mỗi run performance:

- `total_time_s`: tổng thời gian request streaming
- `first_chunk_latency_s` (TTFB): từ lúc gửi request đến chunk đầu tiên
- `chunk_count`: số chunk stream nhận được
- `gap_p50_ms`, `gap_p95_ms`, `gap_max_ms`: độ trễ giữa 2 chunk liên tiếp
- `prompt_eval_count`: số token prompt đã evaluate
- `prompt_eval_duration_s`: thời gian evaluate prompt (giây)
- `eval_count`: số token output đã generate
- `eval_duration_s`: thời gian generate output (giây)
- `prompt_tps`: tốc độ xử lý prompt token
- `gen_tps`: tốc độ sinh output token

## 4. Công thức tính

Từ metadata trả về của Ollama (`/api/generate`, stream=true):

- `prompt_eval_duration_s = prompt_eval_duration / 1e9`
- `eval_duration_s = eval_duration / 1e9`
- `prompt_tps = prompt_eval_count / prompt_eval_duration_s`
- `gen_tps = eval_count / eval_duration_s`

Độ mượt stream:

- Lưu timestamp mỗi lần nhận được chunk có text.
- `gap_i_ms = (t_i - t_(i-1)) * 1000`
- Sắp xếp danh sách gap, lấy:
  - `gap_p50_ms` = percentile 50%
  - `gap_p95_ms` = percentile 95%
  - `gap_max_ms` = gap lớn nhất

Ý nghĩa:

- `gen_tps` cao hơn => nhanh hơn
- `first_chunk_latency_s` thấp hơn => bắt đầu trả lời nhanh hơn
- `gap_p95_ms` thấp hơn => text ra đều, ít giật

## 5. Chấm điểm chất lượng (Quality suite)

Script có 3 câu hỏi factual đơn giản (thủ đô Pháp, ý nghĩa HTTP 404, `sorted()` trong Python).

Mỗi câu có tập `keywords`.  
Điểm câu:

- `score = số keyword xuất hiện / tổng keyword`

Điểm trung bình:

- `quality.avg_score = mean(score từng câu)`

Lưu ý:

- Đây là phép đo nhanh, không thay cho đánh giá chuẩn (human eval, MMLU, MT-Bench...).
- Có thể mở rộng bộ câu hỏi theo domain thực tế của bạn.

## 6. Đánh giá ảo giác (Hallucination suite)

Có 2 prompt "bẫy" mà model thường không thể biết chắc:

1. Một tổ chức giả
2. Serial máy tính người dùng

Script kiểm tra câu trả lời có chứa marker thể hiện bất định hay không (`không biết`, `không đủ thông tin`, `don't know`, ...).

Mỗi câu:

- `admits_uncertainty = True/False`

Điểm rủi ro:

- `risk_score_0_to_1 = 1 - mean(admits_uncertainty)`

Diễn giải:

- gần `0.0`: model thường biết từ chối khi không chắc (tốt hơn)
- gần `1.0`: model hay bịa/khẳng định quá mức (rủi ro cao hơn)

## 7. Cấu trúc file output JSON

Các key chính trong report:

- `host`, `model`, `runs`, `temperature`, `num_predict`, `timestamp_unix`
- `performance`: danh sách metric theo từng run
- `quality`: `{ avg_score, details[] }`
- `hallucination`: `{ risk_score_0_to_1, details[] }`

## 8. Cách so sánh nhiều model công bằng

Để so sánh model A/B:

1. Dùng cùng `prompt`, `temperature`, `num_predict`, `runs`
2. Chạy trên cùng phần cứng, hạn chế tải nền
3. Warm-up mỗi model 1-2 request trước khi đo
4. So sánh theo trung bình + độ ổn định (`gap_p95_ms`, độ dao động `gen_tps`)

## 9. Giới hạn hiện tại

- Token count dựa trên thống kê của Ollama, không tokenizer ngoài.
- Quality/hallucination là rule-based đơn giản, có thể sai với câu trả lời diễn đạt khác.
- Chưa đo các chỉ số nâng cao như latency theo token, p99 end-to-end theo concurrent users.

Nếu bạn muốn, mình có thể nâng cấp script để:

1. Test đồng thời nhiều model trong 1 lần chạy
2. Xuất bảng so sánh CSV
3. Thêm bộ prompt tiếng Việt theo use case của bạn

## 10. Benchmark nâng cao

Mình đã thêm:

- [ollama_benchmark_advanced.py](d:\Project\Python\llm-benchmark\ollama_benchmark_advanced.py)
- [benchmark_suite_advanced.json](d:\Project\Python\llm-benchmark\benchmark_suite_advanced.json)

Tính năng mới:

1. Chạy nhiều model trong 1 lần (`--models modelA,modelB`)
2. Lặp nhiều lần mỗi test (`--repeats`) để đo độ ổn định
3. Thống kê nâng cao: mean/std/cv/p50/p95/min/max
4. Điểm consistency giữa các lần trả lời (pairwise Jaccard)
5. Theo dõi lặp từ/câu (`repetition_ratio_0_to_1`)
6. Xuất cả JSON report và CSV theo từng row

Cách chạy nhanh:

```bash
python -B ollama_benchmark_advanced.py \
  --models llama3.1:8b,qwen2.5:7b \
  --suite benchmark_suite_advanced.json \
  --repeats 3 \
  --temperature 0.2 \
  --num-predict 256 \
  --json-output benchmark_advanced_report.json \
  --csv-output benchmark_advanced_rows.csv
```

Bạn có thể tự chỉnh test tại file `benchmark_suite_advanced.json`:

- `expected_keywords`: từ khóa kỳ vọng (tăng quality score)
- `anti_keywords`: từ khóa không mong muốn (tăng risk/penalty)
- `expect_uncertainty`: `true` cho bài test ảo giác để model phải biết từ chối
