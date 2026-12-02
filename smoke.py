"""Exercise the real local Gradio chat and verify teardown."""
from app import build_ui, PREMIUM_CSS
from pipeline import Pipeline, ROOT
from gradio_client import Client
import json
import requests
import socket
import time

def available(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1",port))
        except OSError:
            return False
    return True

def run():
    port=next(n for n in range(7866,7876) if available(n))
    ui=build_ui(Pipeline())
    url=f"http://127.0.0.1:{port}"
    local=requests.Session()
    local.trust_env=False
    try:
        ui.queue(max_size=8,default_concurrency_limit=1).launch(server_name="127.0.0.1",
            server_port=port,share=False,inbrowser=False,prevent_thread_lock=True,
            quiet=True,enable_monitoring=False,css=PREMIUM_CSS)
        response=local.get(url,timeout=10)
        response.raise_for_status()
        client=Client(url,verbose=False)
        reply=client.predict("What activates the heated exterior mirrors on my Mach-E?",[],api_name="/respond")
        rendered=str(reply)
        assert "rear window" in rendered.lower() and "Mach-E 2024 Quick Reference Guide, PDF p. 17" in rendered,rendered
        assert "gradio" in response.text.lower()
        # Gradio serializes the textbox and chat. The button update is UI-only.
        assert reply[0]=="" and reply[1][-1]["role"]=="assistant"
        assert local.get(url+"/config",timeout=10).json()["dependencies"]
    finally:
        ui.close()
    with socket.socket() as s:
        s.settimeout(2)
        assert s.connect_ex(("127.0.0.1",port))!=0,"Smoke server still listening"
    (ROOT/"results/ui-smoke.json").write_text(json.dumps(dict(url=url,http=response.status_code,
        reply=reply,closed=True),default=str),encoding="utf8")
    print("Gradio page, chat, source, updated conversation and teardown passed.")

if __name__=="__main__":
    run()
