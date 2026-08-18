# 레거시 코드

`gui_app.py`, `gui_desktop.py`는 초기에 시도했던 PyQt/QWebEngineView 기반 데스크톱 GUI입니다.
이 환경(가상화 VDI)에서 QtWebEngine의 GPU 컨텍스트 생성이 실패해 화면이 항상 빈 화면으로 뜨는
문제 때문에 `pywebview`(Windows WebView2 기반) 방식인 `gui_webdesktop.py`로 완전히 대체되었습니다.

현재 앱은 `gui_webdesktop.py`만 사용합니다. 참고용으로만 남겨둔 코드이며, 더 이상 유지보수하지 않습니다.
