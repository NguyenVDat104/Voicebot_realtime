# Biên bản kiểm thử Voicebot · 18/12/2026

## Kiểm tra bổ sung khi Edge-TTS gián đoạn

Bản đối chiếu cho đợt này là `1fd3593`. Đã khởi động lại Voicebot trên 127.0.0.1 cổng 8000 và xác nhận `/ready` trả về `tts_local: true`. Không thay đổi `.env`. Các phép thử dùng câu mẫu, n8n giả và dữ liệu tách riêng. Không dùng cuộc hội thoại của người dùng.

| Bài thử | Kết quả |
| --- | --- |
| Tái hiện qua WebSocket v2 | Trước khi sửa, câu thứ hai nhận 0 byte cả ba lần thử và Đọc lại cũng thất bại. Sau khi sửa, Edge-TTS 7.4.2 thực tế đóng kết nối khi đọc câu thứ hai ở cả hai lượt. Piper đọc bù thành công, mỗi lượt có đủ hai MP3 giải mã được. n8n giả được gọi đúng một lần. |
| Hai giọng ưu tiên | Nghe thử Hoài My và Nam Minh qua Edge-TTS thật trả về MP3 lần lượt 22.320 và 20.736 byte. |
| Kiểm tra tiếng Việt | PhoWhisper nhận dạng lại đúng các từ trong hai câu mẫu do Piper tạo. Thử thêm 8 văn bản ở tốc độ −20%, 0% và +30%, gồm câu dài, số, phần trăm, tên viết tắt và ngày giờ. 9 đoạn MP3 giải mã được, đều có tín hiệu. Đây là kiểm tra mẫu, chưa đánh giá chất lượng phát âm toàn diện. |
| Python và DSP | 33 bài unittest qua, gồm dữ liệu rỗng, MP3 hỏng, im lặng, vượt kích thước, ngắt giữa câu, timeout, hủy lúc suy luận, tách lượt, v1/v2, lỗi cả hai bộ đọc và Đọc lại. Ruff, pip check, cú pháp JavaScript và chuyển đổi PCM 16/44,1/48 kHz qua. |
| Chromium | Đã kiểm tra 14 kích thước. Khi giả lập ngắt Edge giữa câu, trình duyệt phát xong đúng 4 đoạn qua hai lượt và chỉ có một câu trả lời chữ. Các bài thử Space, Esc, bật tắt mic, chặn phát, mất kết nối, đăng nhập, lịch sử, xuất và xóa qua. Bài giữ Space ban đầu phụ thuộc vào chờ cố định 520 ms. Đã đổi sang đếm ít nhất 8.000 mẫu PCM có tín hiệu và xác nhận mỗi lần nhả phím chỉ gửi một lệnh chốt. |
| Docker và Nginx | Build thành công. Container không có mạng nhận lỗi DNS khi gọi Edge-TTS và tạo được 19.897 byte MP3 tiếng Việt bằng Piper. Kiểm tra giải mã, SQLite, WebSocket, HTTPS, cookie Secure, WSS và cấu hình Compose đều qua. Container thử không có cache PhoWhisper nên báo thiếu STT, độc lập với kiểm tra TTS. |

Chạy lại bằng `python -m unittest discover -s tests`, `node tests/media.mjs`, `python tests/layout.py --all` và `python tests/layout.py --local-voice`. Bộ trình duyệt dùng Chromium của Playwright và FFmpeg. Có thể đặt `VOICEBOT_TEST_PYTHON` trỏ vào môi trường Python của backend nếu cài Playwright riêng. Chưa thử thiết bị mic, loa vật lý hoặc workflow n8n thật.

## Đợt nghiệm thu ban đầu

Bản đối chiếu là `main` tại `0e7e8e5`. Cả hai diff ban đầu trống. Tệp JavaScript đang phục vụ tại cổng 8000 lúc khảo sát trùng bản gốc. Không khởi động lại tiến trình đó, không đổi `.env`, không gửi giọng thật, không chạy workflow thật. Các thử nghiệm dùng DB tạm, host 127.0.0.1 cổng 18765 và container tách mạng. Kiểm tra này chưa thay thế nghiệm thu cuộc gọi trực tiếp.

## Thay đổi chính

| Mức | Nguyên nhân và hành vi cũ | Xử lý và vị trí |
| --- | --- | --- |
| P0 | Sai mật khẩu vẫn thành công, trình duyệt tự cấp Admin, không xác minh mã hội thoại | main.py, services/auth.py, store.py và gateway.py dùng Argon2id, cookie giới hạn thời gian, thu hồi và kiểm tra chủ tài khoản cho HTTP lẫn socket. Khách phải chủ động chọn dùng thử. |
| P0 | Webhook hiện ở health và log chứa nội dung. Địa chỉ WebSocket thay được tự do | Tách liveness và readiness, giảm log, giới hạn Origin, gói, tần suất, phiên, cài đặt và hàng chờ. Chỉ nối cùng máy chủ. .dockerignore và .gitignore loại tệp riêng. |
| P0 | Thẻ có chiều cao cứng, tràn khung, trạng thái chưa kết nối sai | static/index.html, style.css, app.js và ui.js dùng viewport động, vùng cuộn riêng, drawer, menu, nút kết thúc, trạng thái mic và trình phát tách biệt. DOM dùng textContent. |
| P0 | Nhiều socket và tác vụ cho một người dùng, gói trễ phát lẫn, Space không đóng mic | services/gateway.py, turn.py và static/app.js dùng một socket đang mở/chờ, session_id, turn_id, mã câu và xác nhận phát. Ngắt hủy cả hai tác vụ. Esc trước xác nhận chốt lượt đã gửi thành “Đã ngắt”. |
| P0 | Nghe lại dựa vào số gói và URL bị thu hồi nhầm | static/media.js nhận mốc theo số mẫu ở vad.py. Mỗi lần phát có URL riêng. Đóng mic ngay cả khi quyền được trả muộn. |
| P1 | Cắt ở 8 giây, mất mẫu 0 và âm đầu. Thiếu mô hình trả câu giả | audio_processing/vad.py, stt.py và static/media.js giữ pha lấy mẫu, cửa sổ đầu, phần dư và giới hạn 30 giây/lượt. Kiểm tra ONNX và dùng RMS khi cần. STT không trả câu cố định hoặc loại nguyên câu vì chứa “hẹn gặp lại”. |
| P1 | Parser mất bản ghi cuối, chưa tách đúng SSE, đọc sau khi nhận hết văn bản | services/n8n_client.py, turn.py, audio_processing/tts.py nhận nhiều kiểu dữ liệu, tách câu, đọc đồng thời với nhận chữ. Lỗi sau byte đầu không thử đọc chồng. Đọc lại độc lập n8n. |
| P1 | Lịch sử lẫn người, nút làm mới xóa dữ liệu, chỉ số giả | static/views.js, app.js, visuals.js và store.py quản lý lịch sử v2 theo tài khoản, ngày, phiên, lượt và thời điểm. Tách tải lại, tạo, xuất, xóa. Phân tích chỉ dùng số đo có thật trong phiên trang. |
| P1 | Đường dẫn BAT cố định, container thiếu kho bền, mẫu n8n thiếu model | launcher.py, hai BAT, Dockerfile, docker-compose.yml, docker-compose.dev.yml, nginx.conf, requirements.txt, .env.example và n8n_voicebot_workflow.json. Mẫu n8n có Chat Model nhưng để tắt, chưa có credential. |
| P2 | Nhiều nhãn lặp và sóng mô phỏng | Giao diện ứng dụng tiếng Việt với nền xanh đen, tím chàm cho mic, cyan cho trạng thái thu. Logo SVG riêng. Hình cầu Canvas lấy dữ liệu AnalyserNode từ mic hoặc trình phát. Có chế độ giọng nói, chat, toàn màn hình, nghe thử, tìm kiếm, sao chép, biểu đồ và bảng thời gian. |

## Kết quả

| Kiểm tra | Kết quả và giới hạn |
| --- | --- |
| Hồi quy trước sửa | Đã tái hiện mật khẩu sai trả 200 và /health khác trạng thái tối thiểu. Ở bản gốc, Chromium phát hiện mic không bấm được ở 1024×768, 390×844, 375×667 và 360×800. Nút gửi cũng mất ở 375×667. Bài thử gốc chỉ xét các nút chính, không đo phần phím tắt bị cắt. |
| Python | 23 ca qua. Có hai tài khoản thử, phiên khách, hết hạn, logout, hai socket, sai Origin, set_session, timeout, giao thức cũ và mới, ngắt trong STT/n8n/TTS, âm thanh trước khi n8n hoàn tất, gói điều khiển trễ, im lặng, nhiễu tổng hợp, câu dài, lỗi API, TTS rỗng hoặc lỗi giữa câu, parser theo từng byte UTF-8 và cách đọc số tiếng Việt. |
| DSP | Node kiểm tra 7 giây ở 16, 44,1 và 48 kHz. Đúng số mẫu, pha, biên độ và mẫu bằng 0. ONNX chạy với trọng số đi kèm faster-whisper. Bài chen ngang dùng RMS và sóng tổng hợp, không đo chất lượng nhận giọng người. |
| Trình duyệt | Chromium tự động với DB trong RAM, máy chủ FastAPI thật và STT/n8n/TTS giả. Có giải mã MP3 tổng hợp 440 Hz bằng trình duyệt, kiểm tra chỉ một socket khi chuyển từ chữ sang mic, ba lượt giọng, nghe lại, nhả Space, Esc, đổi chế độ/tab, quyền mic muộn, ngắt mạng, mở lại, chặn phát, 6 chu kỳ bật/tắt, URL, F5, xuất JSON, xóa riêng, đăng ký và đổi tài khoản, quota storage. HTTP 401 lúc chưa đăng nhập và lỗi mạng do bài thử cố ý chặn đăng nhập là kết quả mong đợi. |
| Bố cục | Đạt kiểm tra 5 trang và bấm mic, kết thúc, nhập và gửi ở 1920×1080, 1440×900, 1366×768, 1280×720, 1024×768, 768×1024, 430×932, 390×844, 375×667, 360×800, 844×390, 320×568, 375×385, 640×360. Thử nhập dài, vị trí, hit-test và mở hộp thoại. Khung thấp mô phỏng phần nhìn thấy khi có bàn phím. |
| Windows | Python 3.10.20 trong môi trường chatbot. FastAPI 0.136.1, faster-whisper 1.2.1, CTranslate2 4.8.2, ONNX Runtime 1.23.2, edge-tts 7.3.1. Đã nạp PhoWhisper CPU int8 từ cache với tải mạng bị tắt. Torch không cài và không còn cần cho đường ONNX. Đã thử Uvicorn trên cổng riêng. BAT chỉ kiểm tra mã, chưa mở làn ứng dụng thật. |
| Docker | Build thành công trên Docker Desktop. Đã chạy Python 3.11, tài khoản không phải root, không lộ .env, không gắn dữ liệu máy chủ, không công bố cổng, tắt mạng. Khi không có cache, /ready báo degraded, stt unavailable và vad onnx. SQLite, đăng nhập khách, WebSocket ping, logout đều qua. Cả hai cấu hình Compose qua config --quiet. Chưa bật Compose với .env thật. |
| Nginx | Trong container thử riêng, nginx -t, HTTPS với chứng chỉ tạm được xác minh, cookie Secure và kết nối WSS qua Nginx nhận pong đều qua. Chưa kiểm tra domain hoặc chứng chỉ triển khai thực. |
| Chất lượng mã | Ruff, Node kiểm tra cú pháp, git diff --check và JSON workflow qua. Mẫu n8n chưa thử import trên instance thật. |

[Desktop 1440](docs/voicebot-1440.png) · [Laptop 1280](docs/voicebot-1280.png) · [Mobile 390](docs/voicebot-390.png) · [Mobile 375](docs/voicebot-375.png)

### Đối chiếu bằng design-taste-frontend

`GATE: FAIL 24 (round 1 of 3)` là kết quả riêng của trình kiểm tra trang giới thiệu phần mềm. Ba lần gọi cho kết quả 29, 24 và dùng lại 24 phát hiện. Không áp dụng miễn trừ. Đã bổ sung nhãn nhìn thấy và viền focus cho ô nhập, sửa phân cấp tiêu đề và thêm dấu chọn điều hướng. Các bài Playwright trong repo đánh giá trực tiếp hành vi của ứng dụng.

| Nhóm còn mở | Số phát hiện | Đánh giá |
| --- | ---: | --- |
| hero-fill, hero-screen, cta, copy-fact, moment-none | 6 | Công cụ xem thanh tiêu đề là phần giới thiệu sản phẩm. Màn hình dùng để trò chuyện, hành động chính là nút mic, chuyển động là hình cầu theo audio. Không thêm giá bán, văn bản mời mua hay hiệu ứng cuộn trang. |
| one-section, section-height | 3 | Thanh tiêu đề và vùng thao tác cùng nằm trong một viewport. Người dùng cần nhìn thấy điều khiển và nội dung cùng lúc. |
| container-edges, row-lines, off-grid | 13 | Khoảng lề của sidebar, liên kết bỏ qua điều hướng, nút toàn màn hình, khung nhập và phần hội thoại khác lưới đối xứng của trang giới thiệu. Giữ sidebar và vùng bấm theo từng chức năng. |
| split-pair, flush | 2 | Hai vùng mic và hội thoại có điểm căn khác nhau. Thanh chuyển chế độ gần đường phân cách ở màn hình thấp. Đã rà ảnh và hit-test, chưa phát hiện mất điều khiển ở các cỡ trên. |

Cảnh báo phụ gồm 401 khi chưa có phiên, quy tắc độ dài và động từ tiếng Anh cho nhãn tiếng Việt, tiêu đề, dấu cảm thán, căn chữ, tương phản nút đang chọn, khoảng cách, liên kết bỏ qua, trạng thái form và metadata chia sẻ. Giao diện dùng thông báo tiếng Việt, nhãn trạng thái, shortcut và SVG nội bộ. Chưa thêm ảnh chia sẻ hoặc thông tin tên miền. Không có ảnh, tên nhân vật hay số liệu quảng cáo giả.

## Lệnh kiểm thử tái lập

Cài requirements.txt bằng Python 3.10 hoặc 3.11. Kiểm tra giao diện cần Playwright cho Python, Chromium, ffmpeg trên PATH và cổng 18765 trống. Node 25.2.0 đã dùng cho bài DSP. Chạy tại thư mục dự án.

```powershell
python -B -m unittest discover -v -s tests
node tests/media.mjs
python -B -m tests.benchmark
python -m pip install playwright ruff
python -m playwright install chromium
python -B tests/layout.py --baseline
python -B tests/layout.py --all
ruff check main.py launcher.py services audio_processing tests
git diff --check
```

Khi Python chạy Playwright khác Python chạy backend, đặt biến sau trước khi chạy layout.py. Chỉ dùng đường dẫn này nếu môi trường đã có trên máy.

```powershell
$env:VOICEBOT_TEST_PYTHON = 'C:\Anaconda\envs\chatbot\python.exe'
```

Chạy thử Docker riêng, không dùng .env. Mẫu proxy chỉ dùng để kiểm thử.

```powershell
docker compose config --quiet
docker compose -f docker-compose.yml -f docker-compose.dev.yml config --quiet
docker build -t voicebot-acceptance:local .
Get-Content tests/container_smoke.py -Raw | docker run --rm --network none -e WHISPER_OFFLINE=true -e HF_HUB_OFFLINE=1 -i voicebot-acceptance:local python -
docker build -f Dockerfile.proxy-test -t voicebot-proxy-test:local .
Get-Content tests/proxy_smoke.py -Raw | docker run --rm --network none -i voicebot-proxy-test:local
```

## Cách đo

Mốc trên server dùng perf_counter, trên trình duyệt dùng performance.now. Các số sau đều là ms. Bảng từng lượt tách lỗi, ngắt và hoàn tất. Thống kê chỉ dùng mẫu thành công có giá trị, p50 từ 2 mẫu, p95 từ 20 mẫu theo hạng gần nhất tính bằng ceil(q × n). Lượt gõ chữ thiếu STT được bỏ khỏi thống kê STT.

| Số đo | Mốc đầu và cuối |
| --- | --- |
| stt_ms | Trước và sau lời gọi nhận dạng kể cả chờ tài nguyên, Groq và dự phòng nếu có. |
| llm_first_ms, llm_ms | Bắt đầu lấy dữ liệu n8n tới phần chữ đầu khác khoảng trắng và tới khi nhận xong. Có thể gồm chờ khi hàng đợi câu đầy. |
| tts_ms | Lần gọi tạo giọng đầu tới byte âm thanh đầu tiên. |
| total_ms | Lượt xử lý trên server bắt đầu tới byte âm thanh đầu. Không gồm VAD trước khi chốt, truyền đủ câu, giải mã và phát. Không cộng các bước có thể chồng nhau. |
| send, release, turn_start | Gửi chữ, nhả Space hoặc nhận turn_start khi nói liên tục tới playing đầu tiên. Không lấy mốc nhận mã lượt làm thời điểm người nói dứt lời. Đây là ước lượng trình duyệt, kể cả khi tắt tiếng. |
| vad_barge_ms, stop_ms | Khoảng mẫu thu từ cửa sổ có giọng đầu trong chuỗi tới khi VAD xác nhận. Tách riêng khoảng trình duyệt thực thi dừng và dọn trình phát khi ngắt. Không bao gồm đo sóng ra khỏi loa. |

So sánh giả lập trên máy Windows, 10 cặp thử. Cùng hai câu, chờ 80 ms giữa hai đợt văn bản, 30 ms trước audio mỗi câu. Trung vị đến byte đầu **124,25 ms khi đợi đủ chữ và 31,70 ms khi xử lý gối đầu**. Nhánh đối chiếu mô phỏng chiến lược cũ. Kết quả không đại diện thời gian thực của n8n, Groq hay Edge-TTS. Khoảng một khối ở 16 kHz theo số mẫu là 256 ms với 4.096 mẫu và 64 ms với 1.024 mẫu. Chưa đo tải CPU và trễ thiết bị vật lý dưới hai cấu hình.

## Phần cần xác minh khi nghiệm thu thật

1. Dùng tài khoản thử và workflow n8n riêng đã kết nối Chat Model, kiểm tra JSON một lần và stream thật. Thử mất mạng ở từng bước. So sánh Auto với Local bằng audio được phép dùng, ghi lại thiết bị, mạng, trình duyệt, bản mô hình và số lượt. Không suy ra khả năng nhớ hoặc RAG từ mẫu.
2. Mỗi điều kiện thử ít nhất 20 lượt nói riêng và 20 lượt gõ. Đọc câu ngắn, câu dài hơn 8 giây, tên riêng, số âm và thời gian. Nói nhỏ, xa mic, bật quạt, dùng tai nghe rồi loa ngoài. Xem lại đoạn mic để đối chiếu âm đầu/cuối, tỷ lệ ngắt nhầm và nhận sai. Xuất số đo từ Phân tích trước khi tải lại.
3. Muốn đo âm thanh vật lý, ghi đồng bộ tín hiệu người nói và đường loa bằng thiết bị kiểm thử được phép dùng. Đánh dấu dứt lời, bắt đầu loa, bắt đầu chen và lúc loa im. Không lấy hiệu đồng hồ máy chủ với đồng hồ trình duyệt.
4. Còn cần thiết bị iOS/Android và bàn phím ảo thật, zoom trình duyệt, phần mềm đọc màn hình, thử tải nhiều giờ, đo heap và kiểm tra rò rỉ dài hạn. Kiểm tra hiện tại theo dõi số socket, track, lượt phát và URL ở tình huống hữu hạn. Chưa tuyên bố đạt toàn bộ WCAG AA hay kiểm định bảo mật triển khai.

## Vận hành và quay lui

Xem [README](README.md) để chạy Windows/Docker, cấu hình Origin, webhook và nhận dạng. Không có bước tự chuyển lịch sử cũ. DB mặc định mới nằm ở data/voicebot.sqlite3 hoặc volume voicebot-data. Giữ riêng các volume và sao lưu DB sau khi dừng ứng dụng nếu có dữ liệu cần giữ. Không chuyển DB hay cookie mới sang bản cũ. Dùng bản phát hành cũ hoặc tạo cây mã riêng bằng `git worktree add --detach ../voicebot-baseline 0e7e8e5` để đối chiếu. Giữ cả client và server cùng phiên bản. Chỉ chạy bản cũ ở môi trường cô lập vì đăng nhập demo chưa an toàn. Không dùng reset cứng hoặc xóa volume. Hai image kiểm thử có tên riêng, không thay thế dịch vụ đang vận hành.
