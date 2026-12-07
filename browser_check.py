"""Validate the historical report with real saved forecasts and capture its views."""
import base64
import json
from pathlib import Path
from io import BytesIO
from PIL import Image
from playwright.sync_api import sync_playwright, expect

root=Path("results").resolve()
data=json.loads((root/"report_metrics.json").read_text())

def emit(name, raw):
    encoded=base64.b64encode(raw).decode()
    for i in range(0,len(encoded),6000):
        print(f"CO_SHOT_{name}_{i//6000} "+encoded[i:i+6000],flush=True)

with sync_playwright() as p:
    browser=p.chromium.launch()
    for name,w,h in [("desktop",1366,900),("mobile",390,844)]:
        page=browser.new_page(viewport={"width":w,"height":h})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.route("http**/*",lambda route:route.abort())
        page.goto((root/"report.html").as_uri())
        expect(page.locator("#trace path")).to_have_count(3)
        assert page.locator("#week option").count()>1
        assert all(len(label)<20 for label in page.locator("#week option").all_text_contents())
        for horizon in ("0","1","6","24"):
            page.locator(f'[data-h="{horizon}"]').click()
            expect(page.locator("#window-stats .stat b").last).to_have_text(f'{data["horizons"][horizon]["test"]["mae"]:.3f}')
            assert page.locator("#comparison tr.active").count()==1
            assert page.locator("#daily rect").count()>1
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            if horizon=="24":
                expect(page.locator("#matched")).to_contain_text("persistence MAE")
                page.locator("#week").select_option("2")
                expect(page.locator("#window-label")).to_contain_text("ridge")
                assert page.locator("#trace path").count()==3
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
                shot=page.screenshot(full_page=True,type="jpeg",quality=85)
                (root/f"report_{name}_24h.jpg").write_bytes(shot)
                emit(f"report_{name}_24h",shot)
        page.locator('[data-h="1"]').click()
        page.locator("#week").select_option("2")
        shot=page.screenshot(full_page=True,type="jpeg",quality=85)
        (root/f"report_{name}_1h.jpg").write_bytes(shot)
        emit(f"report_{name}_1h",shot)
        assert not errors, errors
        page.close()
    browser.close()
for name in ("horizon-comparison","daily-persistence","forecast_examples"):
    with Image.open(root/f"{name}.png") as im:
        im.thumbnail((1500,1100))
        out=BytesIO()
        im.convert("RGB").save(out,format="JPEG",quality=88)
        emit(name,out.getvalue())
print("CO_BROWSER_PASS")
