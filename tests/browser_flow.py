"""Interaction and race checks, real browser, simulated audio and providers."""

from playwright.sync_api import expect


def check_offline_voice(page, url):
    """A real Chromium decoder and real Piper, with Edge and the webhook isolated."""
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script("""
        window.finished = 0
        window.events = []
        const play = HTMLMediaElement.prototype.play
        HTMLMediaElement.prototype.play = function() {
            this.addEventListener('ended', () => window.finished++, {once:true})
            return play.call(this)
        }
        const Socket = WebSocket
        window.WebSocket = class extends Socket {
            constructor(...args) {
                super(...args)
                this.addEventListener('message', e => {
                    if(typeof e.data === 'string') window.events.push(JSON.parse(e.data).type)
                })
            }
        }
    """)
    page.goto(url)
    page.click("#account")
    page.click("#quickDemoLoginBtn")
    expect(page.locator("#logout")).to_be_visible()
    page.fill("#textPromptInput", "Thử đường truyền gián đoạn")
    page.press("#textPromptInput", "Enter")
    expect(page.locator("#noticeText")).to_contain_text("giọng dự phòng", timeout=30000)
    for count in (2, 4):
        if count == 4:
            page.get_by_role("button", name="Đọc lại câu trả lời").click()
        page.wait_for_function("n => window.finished >= n", arg=count, timeout=45000)
        expect(page.locator("#indicatorText")).to_have_text("Bắt đầu trò chuyện")
        expect(page.locator("article.assistant")).to_have_count(1)
        expect(page.locator("#chatContainer")).not_to_contain_text("Có lỗi")
        events = page.evaluate("window.events")
        assert events.count("tts_fallback") == count // 2
        assert events.count("tts_sentence_end") == count == page.evaluate("window.finished")
        assert events.count("bot_response") == 1
        assert "tts_error" not in events and "error" not in events
    assert not errors, errors
    print("Offline Piper: original and replay, 4 MP3s played, one written response OK", flush=True)


def exercise(browser, url):
    context = browser.new_context(permissions=["microphone"])
    page = context.new_page()
    page.set_default_timeout(15000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: print(msg.text[:160]) if msg.type == "error" else None)
    page.add_init_script("""
    window.sockets=[]; window.tracks=[];window.urls=new Set();window.played=0
    window.pcm=0;window.voiced=0;window.forced=0;window.events=[]
    const ws=WebSocket;window.WebSocket=class extends ws{
      constructor(...args){
        super(...args);sockets.push(this)
        this.addEventListener('message',e=>{
          events.push(typeof e.data==='string'?JSON.parse(e.data).type:'audio')
        })
      }
      send(data){
        if(data instanceof ArrayBuffer) {
          const a=new Int16Array(data)
          pcm+=a.length
          if(a.some(x=>Math.abs(x)>1000))voiced+=a.length
        }else if(JSON.parse(data).type==='force_utterance_complete')forced++
        return super.send(data)
      }
    }
    const create=URL.createObjectURL.bind(URL),revoke=URL.revokeObjectURL.bind(URL)
    URL.createObjectURL=b=>{const u=create(b);urls.add(u);return u}
    URL.revokeObjectURL=u=>{urls.delete(u);return revoke(u)}
    const play=HTMLMediaElement.prototype.play
    HTMLMediaElement.prototype.play=function(){
      played++
      for(const kind of ['playing','error','ended','waiting','stalled']){
        this.addEventListener(kind,()=>events.push('media.'+kind))
      }
      return play.call(this)
    }
    // A Web Audio oscillator is the only source reaching the test gateway.
    navigator.mediaDevices.getUserMedia=async()=>{
      const a=new AudioContext(),osc=a.createOscillator(),out=a.createMediaStreamDestination()
      osc.frequency.value=440;osc.connect(out);osc.start()
      const track=out.stream.getTracks()[0], stop=track.stop.bind(track)
      track.stop=()=>{stop();a.close()}
      tracks.push(track)
      if(window.late) await new Promise(r=>setTimeout(r,500))
      return out.stream
    }
    localStorage.setItem('voicebot_chat_history','legacy-unowned')
    """)
    page.goto(url)
    page.wait_for_selector("#mainMicBtn svg")
    click = page.click
    loc = page.locator

    def idle():
        try:
            expect(loc("#indicatorText")).to_have_text("Bắt đầu trò chuyện", timeout=15000)
        except AssertionError:
            print("Last playback events", page.evaluate("window.events.slice(-24)"), flush=True)
            raise

    def send(text):
        page.fill("#textPromptInput", text)
        page.press("#textPromptInput", "Enter")
        expect(loc("#textPromptInput")).to_have_value("")

    def speak(samples=8000):
        # Wall time alone doesn't guarantee Web Audio has produced enough input
        # on a busy host. Require half a second of actual non-silent PCM.
        releases = page.evaluate("() => { window.pcm=window.voiced=0; return forced }")
        page.keyboard.down("Space")
        try:
            page.wait_for_function("n => window.voiced>=n", arg=samples, timeout=10000)
        finally:
            page.keyboard.up("Space")
        page.wait_for_function("n => forced > n", arg=releases)
        assert page.evaluate("forced") == releases + 1
        print("Space PCM, voiced samples, releases", page.evaluate("[pcm,voiced,forced]"), flush=True)

    idle()
    assert not page.evaluate("localStorage.getItem('voicebot_token')")
    click("#account")
    page.route("**/api/auth/demo", lambda route: route.abort())
    click("#quickDemoLoginBtn")
    expect(loc("#authError")).to_contain_text("Không kết nối")
    assert page.evaluate("sockets.length===0")
    page.unroute("**/api/auth/demo")
    click("#quickDemoLoginBtn")
    expect(loc("#logout")).to_be_visible()
    page.wait_for_timeout(180)
    send("Xin chào <img src=a onerror=alert(1)>")
    expect(loc("article.assistant .text")).to_have_text("Mình đã nghe bạn. Chúng ta cùng thử nhé!")
    idle()
    assert page.evaluate("sockets.length===1 && tracks.length===0 && played===2 && urls.size===0")
    assert loc("article img").count() == 0
    print("text, MP3 decode, no mic, safe DOM OK", flush=True)
    click("#mainMicBtn")
    expect(loc("#recordLight")).to_be_visible()
    assert page.evaluate("sockets.length===1")
    click("#voiceMode")
    click("#chatMode")
    click("[data-tab=docs]")
    expect(loc("#recordLight")).to_be_visible()
    click("[data-tab=voicebot]")
    page.focus("#main")
    for i in range(3):
        speak(24000 if i == 0 else 8000)  # First recording also exercises playback interruption.
        expect(loc("article.assistant")).to_have_count(i + 2)
        page.wait_for_timeout(100)
        expect(loc("#interrupt")).to_be_disabled()
        expect(loc("#recordLight")).to_be_visible()
    click("#mainMicBtn")
    idle()
    assert page.evaluate("tracks.every(t=>t.readyState==='ended')")
    expect(loc(".replay")).to_have_count(3)
    loc(".replay").first.click()
    expect(loc("#indicatorText")).to_have_text("Đang phát")
    click("#interrupt")
    page.focus("#main")
    speak()
    expect(loc("article.assistant")).to_have_count(5)
    idle()
    assert page.evaluate("tracks.every(t=>t.readyState==='ended')")
    print("3 voice turns, Space, tabs, replay OK", flush=True)
    send("slow")
    expect(loc("#indicatorText")).to_have_text("Đang suy nghĩ…")
    page.keyboard.press("Escape")
    idle()
    expect(loc(".user").last).to_contain_text("Đã ngắt")
    send("again")
    expect(loc("#indicatorText")).to_have_text("Đang phát")
    click("#mute")
    click("#interrupt")
    click("#mute")
    idle()
    expect(loc("article.assistant").last).to_contain_text("Đã ngắt")
    page.evaluate("window.late=true")
    page.focus("#main")
    page.keyboard.down("Space")
    page.wait_for_timeout(100)
    page.keyboard.up("Space")
    page.wait_for_timeout(650)
    assert page.evaluate("tracks.every(t=>t.readyState==='ended')")
    page.evaluate("window.late=false")
    page.dblclick("#mainMicBtn")
    click("#endCall")
    click("#endCall")
    page.wait_for_timeout(300)
    assert page.evaluate(
        "tracks.every(t=>t.readyState==='ended') && sockets.every(w=>w.readyState===3) && urls.size===0"
    )
    print("late permission, cancellation, repeat end OK", flush=True)
    click("[data-tab=settings]")
    page.select_option("#sttMode", "local")
    click("#saveMainSettingsBtn")
    expect(loc("#saved")).to_contain_text("Đã lưu")
    click("#preview")
    expect(loc("#preview")).to_be_disabled()
    expect(loc("#preview")).to_be_enabled()
    click("[data-tab=analytics]")
    expect(loc("#analysis")).to_contain_text("thành công")
    click("#analyticsResetBtn")
    expect(loc("#analysis")).to_contain_text("Chưa có dữ liệu")
    click("[data-tab=history]")
    expect(loc("#historySessionList button")).to_have_count(1)
    page.fill("#historySearchInput", "<img")
    click("#historySessionList button")
    expect(loc("article.user")).to_have_count(7)
    page.reload()
    expect(loc("article.user")).to_have_count(7)
    click("#tools")
    with page.expect_download() as d:
        click("#exportJsonBtn")
    text = d.value.path().read_text(encoding="utf-8")
    assert "Xin chào" in text and "owner" not in text and "token" not in text
    click("#newChat")
    expect(loc("article")).to_have_count(0)
    send("Một phiên mới")
    expect(loc("article.assistant")).to_have_count(1)
    idle()
    click("#tools")
    click("#deleteOne")
    click("#agree")
    expect(loc("article")).to_have_count(0)
    click("[data-tab=history]")
    expect(loc("#historySessionList button")).to_have_count(1)
    click("[data-tab=voicebot]")
    click("#mainMicBtn")
    expect(loc("#recordLight")).to_be_visible()
    page.evaluate("sockets.at(-1).close()")
    expect(loc("#recordLight")).to_be_hidden()
    expect(loc("#noticeText")).to_contain_text("Đã nối lại", timeout=8000)
    assert page.evaluate("sockets.filter(w=>w.readyState===1).length===1")
    click("#dismiss")
    for _ in range(6):
        click("#mainMicBtn")
        expect(loc("#recordLight")).to_be_visible()
        click("#mainMicBtn")
        expect(loc("#recordLight")).to_be_hidden()
    assert page.evaluate("tracks.every(t=>t.readyState==='ended')")
    page.evaluate("()=>{HTMLMediaElement.prototype.play=()=>Promise.reject(new Error('blocked'))}")
    send("blocked")
    expect(loc("#noticeText")).to_contain_text("chặn phát")
    idle()
    assert page.evaluate("urls.size===0")
    print("reconnect, mic cycles, blocked playback OK", flush=True)
    click("#logout")
    expect(loc("#logout")).to_be_hidden()
    page.reload()
    idle()
    expect(loc("#logout")).to_be_hidden()
    expect(loc("article")).to_have_count(0)
    assert page.evaluate("localStorage.getItem('voicebot_chat_history')==='legacy-unowned'")
    click("#account")
    click("#switchAuth")
    page.fill("input[name=username]", "test_mai")
    page.fill("input[name=password]", "test-account-123")
    page.fill("input[name=name]", "<b>Mai</b>")
    click("#submitLoginBtn")
    expect(loc("#account")).to_have_text("<b>Mai</b>")
    assert loc("#account b").count() == 0
    expect(loc("article")).to_have_count(0)
    page.evaluate("""()=>{const save=Storage.prototype.setItem
        Storage.prototype.setItem=function(k,v){
          if(k.startsWith('vb.settings.')) throw new DOMException('full','QuotaExceededError')
          save.call(this,k,v)
        }
    }""")
    click("[data-tab=settings]")
    click("#saveMainSettingsBtn")
    expect(loc("#saved")).to_contain_text("chưa lưu")
    click("[data-tab=voicebot]")
    page.evaluate("""()=>{
      const ws=sockets.at(-1), listener=ws.onmessage
      ws.onmessage=event=>setTimeout(()=>listener(event),750)
    }""")
    send("slow")
    expect(loc("#indicatorText")).to_have_text("Đang gửi…")
    page.keyboard.press("Escape")
    expect(loc(".user").last).to_contain_text("Đã ngắt")
    idle()
    print("Escape before delayed turn acknowledgement OK", flush=True)
    click("#logout")
    expect(loc("#logout")).to_be_hidden()
    click("#account")
    if loc("#displayLabel").is_visible():
        click("#switchAuth")
    page.fill("input[name=username]", "test_mai")
    page.fill("input[name=password]", "test-account-123")
    click("#submitLoginBtn")
    expect(loc("#account")).to_have_text("<b>Mai</b>")
    expect(loc("article.user")).to_have_count(1)
    expect(loc("article.user")).to_contain_text("slow")
    print("guest to user, registration/login and full storage OK", flush=True)
    assert not errors, errors
    print("settings, history, F5, export, delete, logout OK", flush=True)
    context.close()
