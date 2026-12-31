"""Exercise the real dashboard in two independent browser contexts."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys

from playwright.sync_api import sync_playwright


@contextmanager
def dashboard(binary):
    server = Path(__file__).resolve().parents[1] / "native/web/server.mjs"
    process = subprocess.Popen(["node", str(server), str(binary)], stdout=subprocess.PIPE, text=True)
    try:
        url = process.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


def scenario(url, browser):
    first, second = browser.new_page(), browser.new_page()
    assert first.request.get(f"{url}/value?rev=9&bp=100&overwrite=3").status == 400
    for page in (first, second):
        page.goto(url)
        page.wait_for_function("document.getElementById('base').textContent === '136.61'")
        page.locator("#growth").focus()
        page.keyboard.press("End")
        page.wait_for_function("document.getElementById('total').textContent === '310.69'")
    # Hold a completed old response while the latest request finishes.
    delayed = []
    first.route("**/value?*bp=-100", lambda route: delayed.append((route, route.fetch())))
    first.keyboard.press("Home")
    for _ in range(100):
        first.wait_for_timeout(20)
        if delayed:
            break
    route, prior = delayed.pop()
    first.keyboard.press("End")
    first.wait_for_function("document.getElementById('total').textContent === '310.69'")
    second.keyboard.press("Home")
    second.wait_for_function("document.getElementById('total').textContent === '136.61'")
    with first.expect_request_finished(predicate=lambda r: r.url.endswith("bp=-100")):
        route.fulfill(response=prior)
    first.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    for extra in ("cell=fee", "precs=fee", "succs=fee", "overwrite=3", "report=other"):
        assert first.request.get(f"{url}/value?rev=9&bp=0&{extra}").status == 400
    value = first.request.get(f"{url}/value?rev=10&bp=100")
    assert value.ok and f"{value.json()['pv']:.2f}" == "310.69"
    assert first.locator("#total").inner_text() == "310.69"
    assert second.locator("#total").inner_text() == "136.61"


if __name__ == "__main__":
    with dashboard(Path(sys.argv[1]).resolve()) as address, sync_playwright() as api:
        chromium = api.chromium.launch()
        try:
            scenario(address, chromium)
            print("Two browser sessions, stale response and access denial passed")
        finally:
            chromium.close()
