import base64
import socket
import threading
import time

import webview
from web_app import app as flask_app

PORT = 5175


def run_flask():
    flask_app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True, use_reloader=False)


class Api:
    """브라우저의 <a download> 방식이 이 앱(WebView2 임베드 환경)에서는 파일을
    실제로 디스크에 저장하지 않고 조용히 사라져서, 대신 네이티브 "다른 이름으로
    저장" 대화상자로 직접 저장하도록 JS에서 호출하는 브릿지."""

    def save_exported_file(self, kind, base64_data):
        win = webview.windows[0]
        default_name = "회의록.pptx" if kind == "pptx" else "회의록.pdf"
        file_types = ("PowerPoint 파일 (*.pptx)",) if kind == "pptx" else ("PDF 파일 (*.pdf)",)

        result = win.create_file_dialog(webview.SAVE_DIALOG, save_filename=default_name, file_types=file_types)
        if not result:
            return {"ok": False, "error": "취소됨"}
        save_path = result[0] if isinstance(result, (list, tuple)) else result

        try:
            data = base64.b64decode(base64_data)
            with open(save_path, "wb") as f:
                f.write(data)
            return {"ok": True, "path": save_path}
        except Exception as e:
            return {"ok": False, "error": str(e)}


def wait_for_server(host, port, timeout=15):
    """Flask 서버가 실제로 접속을 받을 준비가 될 때까지 대기 (안 그러면 창이 빈 화면으로 뜸)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def main():
    server_thread = threading.Thread(target=run_flask, daemon=True)
    server_thread.start()

    if not wait_for_server("127.0.0.1", PORT):
        print("경고: Flask 서버가 시간 내에 시작되지 않았습니다.")

    # Windows의 WebView2(Edge) 런타임을 사용 — Qt의 번들 Chromium(QWebEngineView)은
    # 이 PC의 가상화 환경에서 GPU 컨텍스트 생성에 실패해 빈 화면만 떠서 대체함.
    webview.create_window("AI 회의록 생성기", f"http://127.0.0.1:{PORT}/", width=1180, height=800, js_api=Api())
    webview.start(debug=False)


if __name__ == "__main__":
    main()
