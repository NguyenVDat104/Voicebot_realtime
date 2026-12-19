"""Run against the isolated test server, or --baseline with Git's original static files."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
import subprocess

SIZES = [
    (1920, 1080),
    (1440, 900),
    (1366, 768),
    (1280, 720),
    (1024, 768),
    (768, 1024),
    (430, 932),
    (390, 844),
    (375, 667),
    (360, 800),
    (844, 390),
    (320, 568),
    (375, 385),
    (640, 360),
]


def visible(page, selector):
    return page.locator(selector).evaluate("""el=>{
      const r=el.getBoundingClientRect(), x=r.x+r.width/2, y=r.y+r.height/2;
      return r.width>0 && r.height>0 && r.x>=0 && r.y>=0 &&
        r.right<=innerWidth+1 && r.bottom<=innerHeight+1 &&
        el.contains(document.elementFromPoint(x,y))
    }""")


def baseline():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()

        def serve(route):
            url = route.request.url.split("?")[0]
            files = {
                "http://localhost/": ("index.html", "text/html"),
                "http://localhost/static/app.js": ("app.js", "application/javascript"),
                "http://localhost/static/style.css": ("style.css", "text/css"),
            }
            if url not in files:
                return route.abort()
            f, mime = files[url]
            route.fulfill(
                body=subprocess.check_output(["git", "show", "0e7e8e5:static/" + f]),
                content_type=mime + ";charset=utf-8",
            )

        page.route("**/*", serve)
        page.goto("http://localhost/")
        for w, h in SIZES[:10]:
            page.set_viewport_size({"width": w, "height": h})
            page.wait_for_timeout(350)
            print(
                w,
                h,
                [s for s in ["#mainMicBtn", "#textPromptInput", "#sendTextBtn"] if not visible(page, s)],
            )
        browser.close()


if __name__ == "__main__" and "--baseline" in sys.argv:
    baseline()


def check(page):

    results = []
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto("http://127.0.0.1:18765/")
    page.wait_for_selector("#mainMicBtn svg")
    page.emulate_media(reduced_motion="reduce")
    output = Path("test-output")
    output.mkdir(exist_ok=True)
    for w, h in SIZES:
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(130)
        for tab in ["history", "analytics", "settings", "docs", "voicebot"]:
            if w <= 960:
                page.click("#sidebarToggleBtn")
            page.click("[data-tab=" + tab + "]")
            if page.evaluate(
                "document.documentElement.scrollWidth>innerWidth+1 || document.querySelector('.tab-pane:not([hidden])').scrollWidth>document.querySelector('.tab-pane:not([hidden])').clientWidth+1"
            ):
                results.append((w, h, tab, "overflow"))
        for selector in ["#mainMicBtn", "#endCall", "#textPromptInput", "#sendTextBtn"]:
            if not visible(page, selector):
                results.append((w, h, selector))
            else:
                page.click(selector, trial=True)
        if w in [1440, 390, 375, 1280] and h > 440:
            page.screenshot(path=str(output / f"voicebot-{w}.png"))
        page.click("#mainMicBtn")
        page.wait_for_selector("#loginModal[open]")
        page.keyboard.press("Escape")
        page.click("#endCall")
        page.click("#textPromptInput")
        page.fill("#textPromptInput", "Tin nhắn dài " * 80)
        page.click("#sendTextBtn")
        page.wait_for_selector("#loginModal[open]")
        page.keyboard.press("Escape")
        page.fill("#textPromptInput", "")
        print(w, h, "checked", flush=True)
    print("Layout issues", results, "page errors", errors, flush=True)
    assert not results and not errors


def run():
    import time
    import os
    import urllib.request
    import json

    python = os.getenv("VOICEBOT_TEST_PYTHON", sys.executable)
    port = "18765"
    url = "http://127.0.0.1:" + port
    local_voice = "--local-voice" in sys.argv
    proc = subprocess.Popen(
        [python, "-B", "-m", "tests.server", port] + (["--local-voice"] if local_voice else [])
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(250):
            if proc.poll() is not None:
                raise RuntimeError("Fixture unavailable")
            try:
                assert json.load(opener.open(url + "/fixture", timeout=0.4))["offline"]
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise TimeoutError()
        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
            )
            page = browser.new_page()
            page.set_default_timeout(15000)
            if local_voice:
                from browser_flow import check_offline_voice

                check_offline_voice(page, url)
                browser.close()
                return
            if "--flow" not in sys.argv:
                check(page)
            page.close()
            if "--flow" in sys.argv or "--all" in sys.argv:
                from browser_flow import exercise

                exercise(browser, url)
            browser.close()
            if "--gate" in sys.argv:
                subprocess.run(["node", os.environ["TASTE_GATE"]], check=True)
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__" and "--baseline" not in sys.argv:
    run()
