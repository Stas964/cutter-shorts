"""
Запуск Cutter Shorts: стартует uvicorn и открывает браузер.
Запуск: python run.py
"""

import threading
import time
import webbrowser

import uvicorn


HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}"


def open_browser():
    time.sleep(1.5)  # дать uvicorn время подняться
    webbrowser.open(URL)


if __name__ == "__main__":
    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run("app:app", host=HOST, port=PORT, reload=True)
