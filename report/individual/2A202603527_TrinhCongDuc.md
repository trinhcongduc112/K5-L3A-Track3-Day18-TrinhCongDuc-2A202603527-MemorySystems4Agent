# Báo cáo cá nhân Day18 Track3 — Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên · Trịnh Công Đức
- MSSV · `2A202603527`
- Phiên bản dùng để tạo kết quả · Bản code đang chờ review ở local. Ghi mã commit sau khi duyệt.
- Môi trường · Linux x86_64, Python 3.12.3, dependency offline theo `lab/config/requirements.txt`.
- Repo cá nhân · [GitHub](https://github.com/trinhcongduc112/K5-L3A-Track3-Day18-TrinhCongDuc-2A202603527-MemorySystems4Agent)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python -m pip check
unset LAB_PROFILE_TTL_SECONDS
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
LAB_FORCE_OFFLINE=1 PROFILE_CONFIDENCE_THRESHOLD=0.7 \
  COMPACT_THRESHOLD_TOKENS=600 COMPACT_KEEP_MESSAGES=4 python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

- **Lịch sử ngắn hạn.** Baseline giữ toàn bộ lượt user và assistant trong RAM theo cặp `(user_id, thread_id)`. Bộ trả lời trích fact từ các lượt user theo thứ tự thời gian. Một thread mới bắt đầu với lịch sử rỗng. Advanced cũng dùng cặp khóa này để hai user có thể dùng cùng nhãn thread mà vẫn được tách biệt. [BaselineAgent](../../lab/src/agent_baseline.py)
- **Hồ sơ bền vững.** Advanced lưu các fact dưới dạng bullet Markdown UTF-8 trong một `User.md` cho mỗi user. `UserProfileStore` từ chối ID chứa ký tự điều khiển hoặc phân tách đường dẫn, mã hóa phần còn lại bằng hex UTF-8 để tránh nhập chung hai ID và kiểm tra đường dẫn sau khi resolve. Ghi hồ sơ qua file tạm cùng thư mục và thay file đích sau khi ghi xong. CRUD cho phép đọc hồ sơ chưa có và thay đúng lần xuất hiện đầu tiên. [UserProfileStore](../../lab/src/memory_store.py)
- **Compact memory.** Khi tổng token ước lượng của summary và messages vượt ngưỡng và có tin cũ để nén, manager giữ nguyên phần recent, gộp phần cũ với summary trước đó và tăng counter của thread. Summary giữ fact mới nhất của mỗi trường và tối đa sáu trích đoạn ngắn cho ngữ cảnh khác. Advanced dành ít nhất một vị trí recent để giữ nguyên message hiện tại khi tính prompt. [CompactMemoryManager](../../lab/src/memory_store.py)
- **Correction và truy xuất.** Bộ trích dựa vào các mẫu khẳng định về người nói. Câu hỏi, địa điểm tạm thời và câu đùa bị lọc theo mẫu. Một giá trị mới cho cùng trường thay bullet cũ trong hồ sơ. Khi trả lời, Advanced lấy fact theo thứ tự summary, recent rồi hồ sơ. Hồ sơ có độ ưu tiên cao nhất để một đính chính trong thread khác vẫn được áp dụng khi quay lại thread cũ. [AdvancedAgent](../../lab/src/agent_advanced.py)

## Benchmark CP4

## Standard

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|:---------|--------------------:|--------------------------:|-----------------------:|-------------------:|------------------------:|--------------:|
| Baseline |                2462 |                     11332 |                  0.000 |              0.000 |                       0 |             0 |
| Advanced |                2583 |                     20007 |                  1.000 |              5.000 |                     388 |             0 |

## Long-Context Stress

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|:---------|--------------------:|--------------------------:|-----------------------:|-------------------:|------------------------:|--------------:|
| Baseline |                2590 |                     21578 |                  0.000 |              0.000 |                       0 |             0 |
| Advanced |                2644 |                      8668 |                  1.000 |              5.000 |                     295 |             8 |

Runner dùng cùng thứ tự hội thoại cho hai agent và hỏi từng câu recall trên một thread riêng ngay sau đoạn training tương ứng. Standard có 10 hội thoại, 101 lượt training và 14 lượt recall. Stress có 1 hội thoại, 16 lượt training và 3 lượt recall. Mỗi agent trong mỗi suite bắt đầu với state tạm sạch. Hồ sơ của cùng user được giữ giữa các hội thoại trong suite. Hai lần chạy riêng cho output giống từng byte. [Runner](../../lab/src/benchmark.py) · [Log benchmark](../../lab/results/benchmark.txt)

| Chỉ số | Cách tính |
|---|---|
| Agent tokens only | Với mỗi lượt, cộng token ước lượng của message user và response assistant. Cộng cả training lẫn recall. |
| Prompt tokens processed | Cộng phần ngữ cảnh ở thời điểm trả lời. Baseline tính lịch sử đầy đủ và message user hiện tại. Advanced tính hồ sơ, summary và recent, trong đó message user hiện tại chỉ xuất hiện một lần. Cả hai bản offline dùng mẫu trả lời trong code và không có system prompt riêng. |
| Cross-session recall | Trung bình điểm trên các câu recall. Sau khi chuẩn hóa NFC và `casefold()`, đủ mọi chuỗi kỳ vọng được 1, khớp một phần được 0,5, không khớp hoặc danh sách kỳ vọng rỗng được 0. |
| Response quality | Trung bình trên các câu recall của `5 × số chuỗi kỳ vọng khớp / tổng số chuỗi kỳ vọng`. Câu có danh sách kỳ vọng rỗng được 0. |
| Memory growth (bytes) | Tổng số byte thực của `User.md` theo từng user sau suite trừ trước suite. Baseline luôn là 0. |
| Compactions | Tổng số lần compact theo cả training thread và recall thread. |

Estimator chung chuẩn hóa NFC, gộp khoảng trắng rồi tính `ceil(số ký tự / 4)`. Giá trị này dùng để so sánh tương đối giữa hai phương án chạy offline.

## Phân tích CP5

- **Recall qua phiên.** Advanced đạt 1,000 ở cả hai suite, với 14/14 câu Standard và 3/3 câu Stress khớp đủ chuỗi. Baseline đạt 0,000 ở cả hai vì recall được hỏi trên các thread trống. Test cá nhân tạo Advanced instance mới trỏ vào cùng state rồi hỏi lại, qua đó kiểm tra khả năng đọc hồ sơ từ đĩa.
- **Hội thoại ngắn.** Standard chưa chạm ngưỡng compact. Chi phí mang hồ sơ theo từng lượt làm prompt Advanced tăng từ 11.332 lên 20.007 token (+76,6%). Agent tokens only tăng từ 2.462 lên 2.583 do các câu trả lời có thêm thông tin truy xuất.
- **Hội thoại dài.** Trong Stress, Advanced compact 8 lần. Prompt giảm từ 21.578 xuống 8.668 token (-59,8%) trong khi agent tokens only tăng từ 2.590 lên 2.644. Khoản giảm nằm ở lịch sử được đưa vào prompt nhiều lần. Ngưỡng 600 kích hoạt quá trình nén khi có tin cũ, nên một message dài hoặc nhóm recent vẫn có thể đưa ngữ cảnh vượt ngưỡng.
- **Giới hạn.** Hồ sơ tăng 388 byte ở Standard và 295 byte ở Stress. Mỗi trường có một giá trị hiện hành, nên việc đính chính không tích lũy cả chuỗi giá trị cũ. Regex có thể hiểu nhầm phát biểu mơ hồ, gặp cách nói chưa hỗ trợ hoặc bỏ sót đính chính. Khi đó hồ sơ có thể giữ sai fact qua các phiên. Summary có thể bỏ mất chi tiết ngoài các trường được giữ và số trích đoạn giới hạn. Ước lượng token phụ thuộc quy tắc bốn ký tự. Điểm quality đo độ phủ chuỗi, có thể chấm cao dù câu trả lời kèm thông tin sai hoặc trích chuỗi kỳ vọng trong câu phủ định. Không có đánh giá chất lượng bằng LLM hoặc đo chi phí API trong các kết quả này.

### Test và lỗi đã sửa

1. Kiểm tra CRUD gồm đọc lại từ một store mới, sửa đúng một lần, đo byte UTF-8, tách ID khác chữ hoa/thường và từ chối ID thoát thư mục.
2. Ép compact nhiều lần, kiểm tra giữ nguyên hai tin gần nhất và giữ tên cũ qua các lần nén. Thread khác giữ lịch sử riêng.
3. So recall giữa hai agent khi đổi thread. Test Advanced sau restart và sau correction, kể cả khi mở lại thread chứa fact cũ. Dùng địa danh ngoài các câu trong dataset và một lượt đi họp để thử lọc nhiễu.
4. So prompt load trên cùng thread dài và kiểm tra tổng agent tokens từ từng cặp message–response.
5. Hai ca ngoài scaffold kiểm tra danh sách sở thích có dấu phẩy kèm câu hỏi và kiểm tra phép cộng prompt khi user hiện tại phải xuất hiện đúng một lần.

Khi đối chiếu từng câu recall, hai câu Standard từng chỉ khớp một phần vì tách mệnh đề ở mọi dấu phẩy làm mất các mục sau mục đầu trong danh sách sở thích. Đã giới hạn tách ở các dấu phẩy mở đầu mệnh đề mới và thêm test với danh sách độc lập. Bản hiện tại có 57 test pass, gồm 27 core, 10 test cá nhân (4 test bonus) và 20 test hạ tầng. Checker xác nhận 39/39 file khóa khớp. [Test cá nhân](../../lab/tests/student/test_agents.py) · [Log core](../../lab/results/pytest-core.txt) · [Log student](../../lab/results/pytest-student.txt)

## Tự đánh giá và bonus

| Tiêu chí | Ước lượng | Bằng chứng |
|---|---:|---|
| C1 | 5/5 | Estimator dùng chung, pass test rỗng và Unicode |
| C2 | 10/10 | Kiểm tra CRUD, UTF-8, tách user và đường dẫn |
| C3 | 15/15 | Giữ recent, giữ fact qua nhiều lần nén, giảm prompt ở Stress |
| C4 | 10/10 | Baseline nhớ cùng thread, có counter và không có profile |
| C5 | 15/15 | Recall sau restart, đo cả profile và compact context |
| C6 | 10/10 | Test correction, câu hỏi, chuyến đi họp và tách user |
| C7 | 10/10 | Hai bảng đủ sáu chỉ số, công thức recall và quality được ghi ở trên |
| C8 | 10/10 | Test spy về thứ tự hội thoại, các thread recall mới và hai lần chạy giống nhau |
| C9 | 5/5 | Bốn test theo scaffold và hai test bổ sung có assertion hành vi |
| C10 | 10/10 | Báo cáo, log chạy thật và lệnh tái hiện. Mã commit sẽ ghi sau review. |

Ước lượng phần bắt buộc 100/100 và bonus 10/10 theo rubric. Điểm chính thức do người chấm xác định, bao gồm phần giải thích của học viên.

### B1 · Ngưỡng tin cậy (3/3)

Advanced dùng `PROFILE_CONFIDENCE_THRESHOLD` để quyết định fact nào được ghi vào hồ sơ. Phát biểu trực tiếp có điểm 1,0, cách nói dè dặt như “hình như” có điểm 0,4. Câu hỏi và câu đùa vẫn bị loại trong bước lọc. Trong test, cả hai cấu hình học “Cà Mau” rồi nhận câu dè dặt về “Cao Bằng”. Ngưỡng 0,4 cập nhật sang Cao Bằng, ngưỡng mặc định 0,7 giữ Cà Mau khi hỏi lại từ instance mới. Lời đính chính chắc chắn sang Sa Đéc được cả hai lưu. Điểm là quy tắc ngôn ngữ, có thể đánh giá sai mức chắc chắn của người nói. [Test và log bonus](../../lab/results/bonus-tests.txt)

### B2 · Memory decay (3/3)

Đặt `LAB_PROFILE_TTL_SECONDS` thành một số dương để bật hết hạn theo từng fact. Advanced lưu thời điểm ghi hoặc xác nhận lại trong comment Markdown của hồ sơ. Câu hỏi recall không gia hạn fact. Nếu hồ sơ cũ chưa có timestamp, lần đọc đầu lấy mốc từ thời điểm sửa file. Khi một fact hết hạn, Advanced xóa giá trị khỏi hồ sơ và dọn recent cùng summary của user đó để lịch sử cũ không đưa giá trị trở lại. Counter đã đo vẫn được giữ.

Test đặt TTL 10 giây và dùng đồng hồ giả. Tên được xác nhận lại ở giây 6. Ở giây 9 cả hai fact còn truy xuất được. Ở giây 10, nơi ở biến mất sau restart và khỏi thread cũ, tên vẫn còn. Ở giây 16, tên cũng hết hạn. Agent đối chứng tắt TTL tiếp tục nhớ nơi ở. TTL có thể quên fact vẫn đúng nhưng lâu không được xác nhận, và dọn lịch sử có thể bỏ mất ngữ cảnh khác của cùng user. [Test và log bonus](../../lab/results/bonus-tests.txt)

### B3 · Live mode (4/4)

Cả hai agent dùng `build_chat_model` khi config bật live. Baseline gửi lịch sử thread, Advanced thêm hồ sơ và ngữ cảnh compact. `force_offline=True` vẫn dùng đường chạy offline. Hai test mock kiểm tra prompt cho từng user, số token từ provider và retry sau lỗi. Phép đối chứng thật dùng llama.cpp build b12927 với Qwen2.5-1.5B-Instruct Q4_K_M qua provider `custom` trên loopback. Dạy cùng một hồ sơ giả rồi tạo instance và thread mới cho mỗi lượt recall.

| Agent | Mode | Recall | Prompt ước lượng | Token vào/ra do provider báo |
|---|---|---:|---:|---|
| Baseline | Offline | 0,0 | 8 | — |
| Baseline | Live | 0,0 | 75 | 99 / 5 |
| Advanced | Offline | 1,0 | 23 | — |
| Advanced | Live | 1,0 | 94 | 129 / 16 |

Live thêm lời hướng dẫn vào prompt và báo token bằng tokenizer của model. Lời đáp live diễn đạt tự nhiên hơn trong ca này, nhưng một câu recall chưa đủ để kết luận model trả lời tốt hơn. Chạy local dùng CPU, RAM và thời gian. Provider từ xa có thể tính phí theo token và nhận nội dung hồ sơ, nên cần xem lại dữ liệu gửi đi. Phép thử dùng dữ liệu giả và không dùng API key. [Log live](../../lab/results/bonus-live.txt)

#### Tái hiện bonus

Chạy test bonus trong môi trường offline:

```bash
.venv/bin/python lab/tools/test_lab.py lab/tests/student/test_bonus.py -q -rA
```

Trong terminal riêng, chạy llama.cpp với bản Q4_K_M đã tải từ trang của Qwen. [llama.cpp b12927](https://github.com/ggml-org/llama.cpp/releases/tag/b12927) · [Model Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)

```bash
llama-server --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --alias day18-qwen --host 127.0.0.1 --port 18841 --ctx-size 2048 \
  --threads 4 --parallel 1 --n-predict 96 --no-webui
```

Từ root repo, cài adapter đã dùng vào venv riêng và chạy so sánh:

```bash
python3 -m venv /tmp/day18-live-venv
/tmp/day18-live-venv/bin/python -m pip install -r lab/config/requirements.txt langchain-openai==1.8.5
env -u LAB_PROFILE_TTL_SECONDS -u PROFILE_CONFIDENCE_THRESHOLD -u CUSTOM_API_KEY \
  LAB_FORCE_OFFLINE=0 LLM_PROVIDER=custom LLM_MODEL=day18-qwen LLM_TEMPERATURE=0 \
  CUSTOM_BASE_URL=http://127.0.0.1:18841/v1 LANGSMITH_TRACING=false NO_PROXY=127.0.0.1,localhost \
  /tmp/day18-live-venv/bin/python lab/src/benchmark.py --live-demo
```

## AI, tài liệu tham khảo và khó khăn

**Công cụ AI** · Sử dụng OpenAI Codex để tham khảo ý tưởng, đề xuất hướng triển khai, gợi ý các hướng tiếp cận và phân tích lỗi trong quá trình thực hiện bài lab. Kết quả được đánh giá thông qua các bộ test, benchmark offline và đối chứng live local.

**Nguồn** · Dùng scaffold, helper xử lý tiếng Việt, hợp đồng benchmark và rubric trong repo. [Helper tiếng Việt](../../lab/src/vi_text.py) · [Hợp đồng phép đo](../../docs/contracts.md) · [Rubric](../../docs/RUBRIC.md)
