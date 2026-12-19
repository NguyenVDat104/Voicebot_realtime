# Voicebot tiếng Việt

Ứng dụng FastAPI phục vụ giao diện HTML/CSS/JavaScript tại `/`. Trình duyệt gửi tiếng nói hoặc câu hỏi gõ phím tới `/ws/audio`. n8n là dịch vụ độc lập. Có thể dùng chat chữ khi máy chủ thiếu mô hình nhận dạng.

## Chạy trên Windows

Tại thư mục chứa `main.py`, chạy trong PowerShell với Python 3.10 hoặc 3.11 x64.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
.\start.bat
```

Nếu đã có môi trường phù hợp, đặt `$env:VOICEBOT_PYTHON` thành đường dẫn tới python.exe trước khi chạy BAT. BAT ưu tiên biến này, tiếp theo là .venv rồi Python trên PATH. Launcher dùng loopback, kiểm tra cổng và đợi /ready. Nó không cài hay khởi động n8n. Để chạy trực tiếp bằng môi trường đã kích hoạt, dùng `python main.py`. Chú ý HOST trong .env cũ có thể là 0.0.0.0. Để chỉ nghe nội bộ, đặt HOST=127.0.0.1.

Lần đầu, `start.bat` tải mô hình [VAIS1000 tiếng Việt](https://huggingface.co/rhasspy/piper-voices/blob/main/vi/vi_VN/vais1000/medium/MODEL_CARD) khoảng 63 MB vào `.voice-models`. Ứng dụng kiểm tra SHA-256 trước khi dùng. Nếu chạy Python trực tiếp, hãy chạy `python -m audio_processing.voice_model` một lần trước `python main.py`. Lệnh này cũng khôi phục tệp hỏng hoặc bị thiếu. Docker tải mô hình khi build. Máy đã có mô hình hợp lệ có thể dùng giọng dự phòng khi mất mạng. Kiểm tra `tts_local` ở [trang trạng thái](http://127.0.0.1:8000/ready) sau khi khởi động. Giá trị `false` nghĩa là giọng dự phòng chưa sẵn sàng.

Mở [trang ứng dụng](http://127.0.0.1:8000/). Nếu cổng đang có bản cũ, cần dừng bản cũ hoặc chọn PORT khác và sửa ALLOWED_ORIGINS trong môi trường khởi chạy. Không chạy giao diện mới với API cũ. Khi đổi cổng, ví dụ 8010, dùng cùng origin cho suốt phiên.

1. Chọn Đăng nhập → Tạo tài khoản hoặc Dùng thử. Không có tài khoản quản trị hay mật khẩu mặc định. Tên đăng nhập gồm 3–40 chữ cái Latin không dấu, chữ số, dấu chấm, gạch dưới hoặc gạch ngang. Mật khẩu 8–128 ký tự.
2. Trong Cài đặt, chọn giọng, tốc độ, mic và cách nhận dạng. Mặc định 700 ms khoảng lặng, ngưỡng 0,50 và tốc độ gốc nếu máy chủ không đặt giá trị khác. Tự động dùng Groq trước khi có khóa. Chọn **Chỉ local** nếu không gửi audio lên Groq. Nhấn Lưu cài đặt và kiểm tra phản hồi. Mic mới được chọn áp dụng khi bật lần sau.
3. Enter gửi chữ, bật mic để nói liên tục hoặc giữ Space ngoài ô nhập và các nút, nhả để chốt. Esc đóng hộp thoại hoặc ngắt phản hồi. Dừng mic tạm ngừng thu. Nút kết thúc đóng âm thanh và socket. Sau khi mất mạng, mic dừng và cần bật lại rõ ràng. Bản nháp không tự gửi lại.
4. Lịch sử cho phép tìm, mở và tiếp tục cuộc trò chuyện. Dấu ba chấm cho phép tải lại, tạo mới, xuất TXT/JSON hay xóa riêng phiên. Khả năng nhớ ngữ cảnh tùy workflow n8n.

## Kết nối n8n

- Đặt N8N_WEBHOOK_URL ở máy chủ. Dùng URL POST của workflow bạn quản lý. Mẫu dùng đường dẫn /webhook/voicebot. Không có lựa chọn chuyển mic đến một URL tùy ý trên giao diện.
- Import [workflow mẫu](n8n_voicebot_workflow.json) vào môi trường thử riêng. Tệp để inactive và không chứa credential. Chọn model được tài khoản hỗ trợ, gắn credential tại Chat Model, kiểm tra dây AI Language Model → AI Agent. Kiểm tra tên trường output sau khi import vì phiên bản node n8n có thể khác nhau. Chỉ bật workflow khi đã chủ động kiểm tra đích và chi phí.
- Mẫu trả một JSON với output. Để có nhiều lượt nhớ nhau, nối bộ nhớ phù hợp với Agent, dùng session_id của webhook làm khóa tách cuộc hội thoại và quy định thời gian giữ bên n8n. Mẫu chưa kèm bộ nhớ hay RAG.
- Nếu môi trường n8n hỗ trợ streaming, cấu hình webhook và node sinh câu trả lời để trả trực tiếp NDJSON hoặc SSE, không gom qua node Respond dạng JSON. Kiểm tra Content-Type và nội dung thực. `text/event-stream` dùng trường data, dòng trống kết thúc sự kiện, [DONE] kết thúc luồng. `application/x-ndjson` dùng từng đối tượng một dòng. JSON đơn hoặc danh sách có các trường output, text, content, response, answer, message hoặc delta. Sự kiện chốt output trùng phần đã gửi sẽ không được đọc lặp. Lỗi HTTP, JSON hỏng và kết quả rỗng báo lỗi riêng.
- Máy chủ gửi session_id, sessionId cùng mã hội thoại và text, chatInput, message cùng nội dung câu hỏi. Giao diện không nhận URL hay khóa webhook. Dùng HTTPS cho dịch vụ từ xa. VOICEBOT_CA tùy chọn là đường dẫn tệp CA dành cho n8n.

## Dữ liệu và giới hạn

| Thành phần | Dữ liệu và thời gian giữ |
| --- | --- |
| Cookie | Mã ngẫu nhiên HttpOnly, SameSite Strict. 8 giờ bình thường, 7 ngày khi ghi nhớ, 1 giờ với khách. Đăng xuất thu hồi ở máy chủ. Đặt SECURE_COOKIE=true dưới HTTPS. |
| SQLite | Tên, mật khẩu băm Argon2id, mã phiên đã băm, văn bản hội thoại, trạng thái và thời gian. Tài khoản và lịch sử lưu qua khởi động lại. Xóa phiên hoặc tất cả theo từng chủ sở hữu. Khách có kho riêng, tự dọn khi đăng xuất hoặc trong chu kỳ khoảng 60 giây sau hết hạn khi máy chủ chạy. |
| Trình duyệt | localStorage giữ cài đặt riêng theo mã người dùng đến khi xóa. sessionStorage giữ mã cuộc trò chuyện của tab. Chỉ giữ tối đa 20 bản ghi nghe lại trong RAM cho cuộc trò chuyện đang mở, cùng bộ đệm PCM giới hạn. F5 hoặc đổi phiên mất bản ghi. Số đo tối đa 500 lượt trong lần mở trang. |
| Dữ liệu cũ | Không đọc, gán, ghi đè hoặc xóa voicebot_chat_history, token và hồ sơ demo cũ. Dữ liệu cũ không có chủ sở hữu tin cậy. Nếu muốn khôi phục, sao lưu riêng từ trình duyệt cũ, đối chiếu chủ sở hữu và thời gian trước khi nhập thủ công. Không tự gán thời điểm tải trang. |
| Bên ngoài | Groq nhận WAV của câu đã chốt khi chọn tự động và có khóa. Local chỉ thay đổi bước STT. n8n nhận văn bản và mã hội thoại. Edge-TTS nhận văn bản đọc, kể cả nghe thử và đọc lại. Việc lưu phía nhà cung cấp do dịch vụ đó quản lý. Xóa ở đây không xóa bản sao bên ngoài. |

Dùng một worker, đặt DB ở thư mục riêng có quyền ghi của tiến trình và bảo vệ bản sao lưu. SQLite không mã hóa nội dung hội thoại. Chỉ cho phép Origin liệt kê trong ALLOWED_ORIGINS, kể cả bắt tay WebSocket. Giới hạn mỗi người dùng 3 socket, khách 1, tổng 32. Khách tối đa 10 cuộc trò chuyện, tài khoản 500. Tối đa 15 hoặc 40 lượt/phút/socket, văn bản 2.000 ký tự, điều khiển 8.192 ký tự và PCM 16 KiB/gói. Uvicorn giới hạn 64 KiB/frame và hàng đợi 8. Khi vượt 30 giây một lượt, hệ thống chốt và dừng mic trên giao diện. Không dùng cấu hình một máy này làm dịch vụ công khai khi chưa rà soát tải, sao lưu, quyền đăng ký và hạn mức nhà cung cấp.

## Luồng xử lý

```mermaid
flowchart LR
  M[Mic] --> F[Lọc và PCM 16 kHz] --> V[VAD] --> S[STT]
  S --> N[n8n]
  K[Gõ chữ] --> N
  N --> C[Hiện chữ]
  N --> Q[Chia câu và hàng đợi] --> T[Edge-TTS] --> A[MP3 từng câu] --> L[Loa]
  T -- Gián đoạn hoặc âm thanh lỗi --> P[Piper tiếng Việt trên máy] --> A
  V -- Nói chen --> X[Hủy lượt và dừng phát]
```

Web Audio lọc cao 85 Hz, lọc thấp 7,5 kHz nếu cần hạ mẫu, nội suy giữ pha và đổi Int16. ScriptProcessor 1.024 mẫu thay cho 4.096. Silero ONNX tải một lần, trạng thái h, c, context riêng mỗi kết nối. RMS dự phòng khi thiếu mô hình hoặc suy luận lỗi. Không tải Torch Hub. Bộ phát hiện dùng cửa sổ 512 mẫu, đệm đầu câu, ít nhất 2 cửa sổ liên tiếp để xác nhận và tối thiểu 250 ms có giọng theo mặc định. Các ngưỡng ngắt khi đang phát là 0,78 và 550 ms tích lũy, khi xử lý là 0,65 và 400 ms. Đây là cấu hình. Độ trễ thực tế còn phụ thuộc âm lượng, tiếng vọng, đóng gói và thiết bị.

STT local mặc định PhoWhisper small CT2 trên CPU int8. Lần đầu có thể tải mô hình từ Hugging Face. Dùng WHISPER_OFFLINE=true với cache sẵn có để cấm tải. Nếu cả hai phương thức nhận dạng không dùng được, nhập chữ vẫn hoạt động. Chỉ chạy một suy luận local đồng thời. Hủy lượt không dừng được thread native đã vào suy luận, kết quả cũ bị bỏ. GPU cần môi trường CTranslate2 tương thích riêng, chưa nghiệm thu.

Nội dung hiển thị giữ nguyên. Phần đọc được tách câu khi đủ dấu phân cách, chuyển một số cách viết số và viết tắt, loại ký hiệu định dạng. Hàng đợi 6 câu giúp tổng hợp khi văn bản vẫn đến. Client đợi đủ MP3 một câu mới phát. Mạng trả JSON một lần vẫn phải đợi n8n xong. Đọc lại gọi TTS từ câu trả lời đã lưu, không gọi lại n8n.

### Khi giọng đọc bị ngắt

Mỗi lượt ưu tiên giọng Edge-TTS đã chọn. Khi có [Piper](https://pypi.org/project/piper-tts/1.9.2/) trên máy, server đợi và kiểm tra từng đoạn MP3 trước khi gửi. Mỗi đoạn đọc tối đa 320 ký tự. Nếu Edge-TTS đóng kết nối, không trả âm thanh, trả MP3 hỏng hoặc mất quá 5 giây, server bỏ dữ liệu dở của đoạn đó. Piper đọc đoạn bị lỗi và các đoạn còn lại của lượt này. Giao diện v2 nhận một sự kiện `tts_fallback` khi có âm thanh dự phòng. Piper có một giọng Việt riêng, áp dụng tốc độ đã chọn. Lượt mới thử lại giọng gốc.

Piper chạy trên CPU và mã hóa MP3 trong RAM. Không gửi nội dung sang nhà cung cấp mới. Nút ngắt hủy việc phát và bỏ kết quả đến muộn. Mỗi tiến trình chỉ chạy một tác vụ Piper cùng lúc. Khi thiếu mô hình, Edge-TTS thử tối đa ba lần trước byte âm thanh đầu tiên. Nếu cả hai cách đều thất bại, văn bản vẫn còn và người dùng có thể chọn **Đọc lại**. Tạo câu trả lời mới vẫn cần n8n hoạt động.

Để tự kiểm tra khi đã cài gói kiểm thử trình duyệt, dùng `python tests/layout.py --local-voice`. Bài thử mô phỏng Edge-TTS ngắt giữa chừng, chạy Piper thật và xác nhận Chromium phát đủ từng câu khi trả lời và Đọc lại. Không dùng hội thoại thật.

## HTTP và WebSocket

- GET /health trả liveness. GET /ready trả chat_configured, stt (local, groq, groq+local hoặc unavailable), vad và trạng thái. Khi STT local thiếu, trạng thái degraded nếu còn webhook cấu hình. Không có webhook trả 503. Readiness chỉ cho biết cấu hình và mô hình tại máy, không xác thực khóa hay gọi thử dịch vụ.
- POST /api/auth/register, /login (username, password, remember tùy chọn, đăng ký cần name), /demo, /logout dưới cùng tiền tố. GET /api/auth/me và /api/settings. GET, POST, DELETE /api/conversations và GET, DELETE /api/conversations/{session_id}. API yêu cầu cookie, trình duyệt bổ sung X-Owner để kiểm tra đổi tài khoản giữa các tab.
- Kết nối mới dùng `/ws/audio?v=2` kèm owner và session_id khi tiếp tục. Phải có cookie cùng Origin hợp lệ. Mã do client gửi luôn được kiểm tra với SQLite. Cài đặt đã lưu được gửi sau session_init. Chỉ settings_applied của máy chủ mới xác nhận thay đổi. Khi không có cài đặt riêng, dùng mặc định máy chủ.
- Client → server gồm user_text, update_settings, set_session, mic_start, mic_stop, force_utterance_complete, client_interrupt, playback_started, playback_paused, playback_ended, playback_failed, preview, read_again, ping và PCM Int16 little-endian 16 kHz mono. request_id liên kết yêu cầu. playback và interrupt cần turn_id đúng.
- Server → client gồm session_init, session_set, settings_applied, vad_activity, no_speech, duration_limit, turn_start, status, user_transcript, bot_thinking, bot_chunk, bot_response, tts_stream_start, tts_sentence_start/end, tts_error, latency_metrics, tts_all_done, interrupt, error, timeout và pong. turn_start.span là khoảng mẫu [đầu, cuối) trong capture_id. MP3 v2 có tiền tố 23 byte gồm ASCII VB2, 16 byte turn_id và 4 byte chỉ số câu big-endian. Loại packet sai mã hoặc sai thứ tự. tts_all_done chỉ báo gửi xong. playback_ended xác nhận trình phát đã cạn hàng đợi.
- Tương thích v1 cho client đã xác thực khi thiếu v=2. MP3 nguyên bản, tts_stream_end và tts_all_done cùng tồn tại. Client v1 cần đăng nhập bằng API mới trước, không dùng token demo. Nên nâng cả hai phía để tránh sự kiện cũ thiếu mã lượt. Socket không có dữ liệu vào 120 giây sẽ nhận timeout và đóng. Sau ngắt mạng lúc thu, thử nối lại tối đa 5 lần, không phát lại yêu cầu.

## Docker và reverse proxy

```powershell
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 600
docker compose down
```

Hoặc dùng docker-start.bat. Cổng 8000 chỉ bind loopback. Hai volume riêng cho SQLite và cache Hugging Face, tài khoản container UID 10001. Không gắn mã nguồn khi triển khai. Bản phát triển dùng `docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build`. Không dùng down -v nếu cần giữ dữ liệu. Nếu đổi volume sang bind mount, cấp quyền đúng UID.

Compose chỉ chạy voicebot. localhost trong container chỉ container đó. Compose đặt N8N_HOST_GATEWAY để ánh xạ host webhook localhost/127.0.0.1 sang host.docker.internal. Nếu n8n ở cùng mạng Docker, dùng tên dịch vụ trong URL. Dịch vụ từ xa dùng URL HTTPS của chính nó. Cổng và ALLOWED_ORIGINS cần khớp địa chỉ trình duyệt.

[nginx.conf](nginx.conf) là ví dụ Nginx trên host. Thay domain, đường dẫn chứng chỉ và Origin HTTPS. Chỉ tin X-Forwarded-Proto từ địa chỉ proxy của bạn qua FORWARDED_ALLOW_IPS, đặc biệt khi đi qua bridge Docker. Giữ WSS, Upgrade và HTTP/1.1. Proxy timeout 180 giây, độc lập timeout nhàn rỗi 120 giây của ứng dụng. Không tắt xác minh chứng chỉ.

## Kiểm thử và đo lường

Xem [biên bản nghiệm thu](ACCEPTANCE.md) để biết môi trường, cách đo, lệnh chạy, giới hạn và cách quay lui. Pipeline.txt và implementation_plan.md là tài liệu thiết kế cũ. Không dùng các mốc hiệu năng trong đó làm số đo hiện hành.
