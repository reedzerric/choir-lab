"""Optional local browser integration check. Requires Playwright and Chrome."""
import argparse
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
from playwright.sync_api import sync_playwright


def exercise(page, source, screenshots=None):
    failures = []
    page.on("pageerror", lambda e: failures.append(str(e)))
    page.on("request", lambda r: failures.append(r.url) if r.url.startswith(("http:", "https:")) else None)
    page.goto(source.resolve().as_uri())
    page.set_default_timeout(8000)
    assert not failures, failures
    js = page.evaluate
    click = page.click
    assert js("ns.length>0 && $('queue').length===ns.length")
    count = js("ns.length")
    assert js("sample.duration>0 || sample.readyState===0")
    click("#play")
    page.wait_for_function("playing && sample.currentTime>.1")
    click("#play")
    page.select_option("#view", label="3D paths")
    for label in ["Staff", "Timbre", "Brightness", "Vibrato", "Stereo balance"]:
        page.select_option("#depth", label=label)
        assert js("!canvas.hidden && canvas.width>250")
    page.select_option("#depth", label="Timbre")
    if screenshots:
        screenshots.mkdir(parents=True, exist_ok=True)
        page.select_option("#window", label="16 s")
        page.locator("#timeline").evaluate("(el)=>{el.value=5.14;el.dispatchEvent(new Event('input'))}")
        if not js("Boolean(data.audit)"):
            page.locator("section").filter(has=page.locator("#chart")).screenshot(path=screenshots/"paths.png")
    page.select_option("#view", label="Sheet music")
    page.locator("#paper [data-note]").first.click()
    assert js("sel>=0")
    if js("Boolean(data.audit)"):
        assert js("!$('audit').hidden && $('referencePaper').querySelector('svg')!=null")
        page.locator("#referencePaper [data-note]").first.click()
        assert js("$('issues').value.startsWith('r')")
        page.select_option("#mode", label="Reference notes")
        click("#play")
        page.wait_for_function("playing && voices.length>0")
        click("#play")
        click("#differences")
        assert js("!audit.enabled()&&$('refPanel').hidden")
        click("#differences")
        page.select_option("#run", label="Previous")
        assert js("data.audit.methods[run].false_positive + data.audit.methods[run].missed > 0")
        page.select_option("#auditFilter", value="errors")
        click("#locate")
        before = js("ns.length")
        click("#adopt")
        assert abs(js("ns.length") - before)==1
        click("#undo")
        assert js("ns.length")==before
        if screenshots:
            page.locator("#refPanel").evaluate("el=>el.open=true")
            page.set_viewport_size({"width":1380,"height":1720})
            page.locator("nav").evaluate("el=>el.style.position='static'")
            page.locator("#sheet").screenshot(path=screenshots/"differences.png")
        page.select_option("#run", label="Refined")
    page.locator("#paper [data-note]").first.click()
    click("#drop")
    assert js("ns.length")==count-1
    click("#undo")
    assert js("ns.length")==count
    with tempfile.TemporaryDirectory() as d:
        for button in ["musicxml", "midi", "csv", "save"]:
            with page.expect_download() as received:
                click("#"+button)
            target = Path(d) / received.value.suggested_filename
            received.value.save_as(target)
            raw=target.read_bytes()
            assert raw
            if button=="musicxml":
                xml = ET.parse(target).getroot()
                assert xml.tag=="score-partwise" and xml.findall("part/measure/note")
            if button=="midi":
                assert raw[:4]==b"MThd"
            if button=="csv":
                assert len(raw.splitlines())==count+1
            if button=="save":
                click("#drop")
                page.locator("#load").set_input_files(target)
                page.wait_for_function("$('state').textContent==='Edits restored'")
                assert js("ns.length")==count
    page.set_viewport_size({"width":390,"height":840})
    for layout in ["Pitch grid","3D paths","Sheet music"]:
        page.select_option("#view", label=layout)
        assert js("document.documentElement.scrollWidth<=innerWidth"),layout
    assert not failures,failures
    print("Playback, view changes, editing, exports and layout passed.",source.name)


if __name__ == "__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder",type=Path,help="The analysis subfolder produced by demo.py")
    args.add_argument("--screenshots",type=Path)
    opt=args.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome",args=["--autoplay-policy=no-user-gesture-required"])
        for name in ("Review.html","Compare.html","Standalone.html"):
            source=opt.folder/name
            if name=="Standalone.html" and not source.exists():
                continue
            page=browser.new_page(viewport={"width":1380,"height":1040})
            exercise(page,source,opt.screenshots if name!="Standalone.html" else None)
            page.close()
        browser.close()
