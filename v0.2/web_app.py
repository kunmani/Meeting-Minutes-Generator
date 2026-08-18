import io
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime
from urllib.parse import urlparse

import pipeline
from flask import Flask, jsonify, request, send_file, send_from_directory

MAX_UPLOAD_BYTES = 500 * 1024 * 1024

app = Flask(__name__, static_folder="web_static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "web_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

HISTORY_DIR = os.path.join(BASE_DIR, "meeting_history")
os.makedirs(HISTORY_DIR, exist_ok=True)
PRESETS_PATH = os.path.join(BASE_DIR, "speaker_presets.json")

ALLOWED_AUDIO_EXT = {".wav", ".m4a", ".mp3"}
MASKED_API_KEY = "********"
JOB_TTL_SECONDS = 3600
DEVICE_TEST_TTL_SECONDS = 120

_jobs = {}
_jobs_lock = threading.Lock()
_file_job_queue = queue.Queue()

_live_sessions = {}
_live_lock = threading.Lock()

_device_tests = {}
_device_tests_lock = threading.Lock()

# 파일 처리와 실시간 녹음이 GPU/CPU 모델을 공유하므로 동시에 돌리지 않는다.
_engine_lock = threading.Lock()
_engine = {"live_session_id": None, "file_job_id": None}


@app.after_request
def _no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


def _result_to_json(result):
    return {
        "display_names": result["display_names"],
        "pitch_by_label": result["pitch_by_label"],
        "transcript_lines": [
            {"start": s, "end": e, "speaker": sp, "text": t} for s, e, sp, t in result["transcript_lines"]
        ],
        "prompt": result["prompt"],
        "minutes": result.get("minutes"),
        "diarized": result.get("diarized", True),
    }


def _safe_upload_filename(filename):
    name = os.path.basename(filename or "")
    name = re.sub(r"[^\w.\-가-힣]", "_", name).strip("._")
    if not name:
        return "audio.wav"
    root, ext = os.path.splitext(name)
    if ext.lower() not in ALLOWED_AUDIO_EXT:
        return None
    return (root[:80] or "audio") + ext.lower()


def _as_bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _public_config(config):
    out = dict(config)
    key = out.get("exaone_api_key") or ""
    out["exaone_api_key_set"] = bool(key)
    out["exaone_api_key"] = MASKED_API_KEY if key else ""
    out["mic_enabled"] = _as_bool(out.get("mic_enabled"), True)
    out["speaker_enabled"] = _as_bool(out.get("speaker_enabled"), True)
    return out


def _is_allowed_ollama_host(host):
    if not host:
        return False
    parsed = urlparse(host)
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").lower()
    if hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    saved = (_load_config().get("ollama_host") or os.environ.get("OLLAMA_HOST") or "").strip()
    return bool(saved) and host.rstrip("/") == saved.rstrip("/")


def _cleanup_expired():
    now = time.time()
    with _jobs_lock:
        expired = [jid for jid, job in _jobs.items() if now - job.get("created_at", now) > JOB_TTL_SECONDS]
        for jid in expired:
            _jobs.pop(jid, None)
    stale_testers = []
    with _device_tests_lock:
        stale = [tid for tid, entry in _device_tests.items() if now - entry.get("last_seen", now) > DEVICE_TEST_TTL_SECONDS]
        for tid in stale:
            stale_testers.append(_device_tests.pop(tid, None))
    for entry in stale_testers:
        tester = entry.get("tester") if isinstance(entry, dict) else entry
        if tester and hasattr(tester, "stop"):
            try:
                tester.stop()
            except Exception:
                pass


def _file_job_worker_loop():
    while True:
        item = _file_job_queue.get()
        job_id, save_path, num_speakers, hint_terms = item
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["progress"] = "처리 대기 중..."
        while True:
            with _engine_lock:
                if _engine["live_session_id"] is None:
                    _engine["file_job_id"] = job_id
                    break
            time.sleep(0.4)
        try:

            def progress_cb(text):
                with _jobs_lock:
                    if job_id in _jobs:
                        _jobs[job_id]["progress"] = text

            result = pipeline.process_audio_file(
                save_path, progress_cb=progress_cb, num_speakers=num_speakers, hint_terms=hint_terms
            )
            result_json = _result_to_json(result)
            _save_history_entry(result_json)
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "done"
                    _jobs[job_id]["result"] = result_json
        except Exception as e:
            with _jobs_lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "error"
                    _jobs[job_id]["error"] = str(e)
        finally:
            try:
                os.remove(save_path)
            except OSError:
                pass
            with _engine_lock:
                if _engine["file_job_id"] == job_id:
                    _engine["file_job_id"] = None
            _file_job_queue.task_done()


def _start_background_workers():
    threading.Thread(target=_file_job_worker_loop, daemon=True, name="file-job-worker").start()

    def janitor():
        while True:
            time.sleep(30)
            try:
                _cleanup_expired()
            except Exception:
                pass

    threading.Thread(target=janitor, daemon=True, name="ttl-janitor").start()


_start_background_workers()


@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "web_templates"), "index.html")


@app.route("/api/health")
def api_health():
    runtime = pipeline.check_runtime()
    with _engine_lock:
        engine = dict(_engine)
        queued = _file_job_queue.qsize()
    return jsonify({"ok": True, "runtime": runtime, "engine": engine, "queued_file_jobs": queued})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        data = request.get_json(force=True)
        existing = _load_config()
        incoming_key = (data.get("exaone_api_key") or "").strip()
        if incoming_key in ("", MASKED_API_KEY):
            # 마스킹 값을 그대로 저장하면 키가 지워지므로, 기존 키를 유지한다.
            # 사용자가 키를 지우면 빈 문자열이 오는데, 빈 값과 마스크를 구분하려면
            # 프론트가 마스크 상태면 MASKED_API_KEY를 보낸다.
            if incoming_key == MASKED_API_KEY:
                incoming_key = existing.get("exaone_api_key", "")
            else:
                incoming_key = ""
        config = {
            "exaone_api_url": data.get("exaone_api_url", "").strip(),
            "exaone_api_key": incoming_key,
            "ollama_host": data.get("ollama_host", "").strip(),
            "ollama_model": data.get("ollama_model", "").strip(),
            "mic_device": data.get("mic_device", "").strip(),
            "speaker_device": data.get("speaker_device", "").strip(),
            "mic_enabled": _as_bool(data.get("mic_enabled"), True),
            "speaker_enabled": _as_bool(data.get("speaker_enabled"), True),
        }
        _save_config(config)
        _apply_config_env(config)
        return jsonify({"ok": True})

    config = _load_config()
    config.setdefault("mic_enabled", True)
    config.setdefault("speaker_enabled", True)
    _apply_config_env(config)
    return jsonify(_public_config(config))


def _set_or_clear_env(env_key, config, config_key):
    """설정 화면에서 값을 지우고 저장하면 환경변수도 함께 지운다.
    (안 지우면 EXAONE/Ollama 설정을 비워도 서버가 켜져 있는 동안은 이전 값이
    계속 적용된 상태로 남는다.) 단, 설정 파일 자체에 해당 항목이 없는 경우
    (최초 실행 등)는 건드리지 않는다 — pipeline 패키지의 Ollama 기본값(setdefault)이
    지워지는 것을 방지하기 위함이다."""
    if config_key not in config:
        return
    value = config[config_key]
    if value:
        os.environ[env_key] = value
    else:
        os.environ.pop(env_key, None)


def _apply_config_env(config):
    _set_or_clear_env("EXAONE_API_URL", config, "exaone_api_url")
    _set_or_clear_env("EXAONE_API_KEY", config, "exaone_api_key")
    _set_or_clear_env("OLLAMA_HOST", config, "ollama_host")
    _set_or_clear_env("OLLAMA_MODEL", config, "ollama_model")
    _set_or_clear_env("MIC_DEVICE", config, "mic_device")
    _set_or_clear_env("SPEAKER_DEVICE", config, "speaker_device")


def _load_config():
    path = os.path.join(BASE_DIR, "gui_config.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_config(config):
    path = os.path.join(BASE_DIR, "gui_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


@app.route("/api/devices")
def api_devices():
    return jsonify(pipeline.list_audio_devices())


@app.route("/api/ollama/models")
def api_ollama_models():
    host = (request.args.get("host") or "").strip() or None
    if host and not _is_allowed_ollama_host(host):
        return jsonify({"models": [], "error": "허용되지 않은 Ollama 호스트입니다. localhost 또는 저장된 호스트만 사용할 수 있습니다."}), 200
    try:
        return jsonify({"models": pipeline.list_ollama_models(host)})
    except Exception as e:
        return jsonify({"models": [], "error": str(e)}), 200


@app.route("/api/devices/test/start", methods=["POST"])
def api_devices_test_start():
    data = request.get_json(force=True)
    kind = data.get("kind")
    device = data.get("device")
    if kind not in ("mic", "speaker"):
        return jsonify({"error": "kind은 mic 또는 speaker여야 합니다."}), 400

    if kind == "mic":
        device = int(device) if device not in (None, "") else None
    else:
        device = device or None

    test_id = uuid.uuid4().hex
    tester = pipeline.DeviceLevelTester(kind, device)
    try:
        tester.start()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    with _device_tests_lock:
        _device_tests[test_id] = {"tester": tester, "last_seen": time.time()}
    return jsonify({"test_id": test_id})


@app.route("/api/devices/test/poll/<test_id>")
def api_devices_test_poll(test_id):
    with _device_tests_lock:
        entry = _device_tests.get(test_id)
        if entry:
            entry["last_seen"] = time.time()
    if not entry:
        return jsonify({"error": "테스트 세션을 찾을 수 없습니다."}), 404
    return jsonify(entry["tester"].get_level())


@app.route("/api/devices/test/stop/<test_id>", methods=["POST"])
def api_devices_test_stop(test_id):
    with _device_tests_lock:
        entry = _device_tests.pop(test_id, None)
    if entry and entry.get("tester"):
        entry["tester"].stop()
    return jsonify({"ok": True})


@app.route("/api/devices/record_playback/start", methods=["POST"])
def api_record_playback_start():
    data = request.get_json(force=True)
    mic_device = data.get("mic_device")
    mic_index = int(mic_device) if mic_device not in (None, "") else None
    speaker_name = data.get("speaker_device") or None

    test_id = uuid.uuid4().hex
    tester = pipeline.RecordPlaybackTester(mic_index=mic_index, speaker_name=speaker_name)
    tester.start()

    with _device_tests_lock:
        _device_tests[test_id] = {"tester": tester, "last_seen": time.time()}
    return jsonify({"test_id": test_id})


@app.route("/api/devices/record_playback/status/<test_id>")
def api_record_playback_status(test_id):
    with _device_tests_lock:
        entry = _device_tests.get(test_id)
        if entry:
            entry["last_seen"] = time.time()
    if not entry:
        return jsonify({"error": "테스트 세션을 찾을 수 없습니다."}), 404
    return jsonify(entry["tester"].get_status())


@app.route("/api/process", methods=["POST"])
def api_process():
    if "file" not in request.files:
        return jsonify({"error": "파일이 없습니다."}), 400

    content_length = request.content_length
    if content_length is not None and content_length > MAX_UPLOAD_BYTES:
        return jsonify({"error": "파일이 너무 큽니다. 500MB 이하만 업로드할 수 있습니다."}), 400

    upload = request.files["file"]
    safe_name = _safe_upload_filename(upload.filename)
    if not safe_name:
        return jsonify({"error": "허용되지 않은 파일 형식입니다. wav, m4a, mp3만 가능합니다."}), 400

    with _engine_lock:
        if _engine["live_session_id"]:
            return jsonify({"error": "실시간 녹음이 진행 중이라 파일 처리를 시작할 수 없습니다. 녹음을 먼저 종료하세요."}), 409

    num_speakers = request.form.get("num_speakers")
    num_speakers = int(num_speakers) if num_speakers not in (None, "") else None
    hint_terms = (request.form.get("hint_terms") or "").strip() or None

    job_id = uuid.uuid4().hex
    save_path = os.path.join(UPLOAD_DIR, f"{job_id}_{safe_name}")
    upload.save(save_path)
    if os.path.getsize(save_path) > MAX_UPLOAD_BYTES:
        try:
            os.remove(save_path)
        except OSError:
            pass
        return jsonify({"error": "파일이 너무 큽니다. 500MB 이하만 업로드할 수 있습니다."}), 400

    queued = _file_job_queue.qsize()
    with _engine_lock:
        busy = _engine["file_job_id"] is not None
    progress = "대기 중..." if queued == 0 and not busy else f"대기열 {queued + 1}번째"
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "progress": progress,
            "result": None,
            "error": None,
            "created_at": time.time(),
        }
    _file_job_queue.put((job_id, save_path, num_speakers, hint_terms))
    return jsonify({"job_id": job_id})


@app.route("/api/job/<job_id>")
def api_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "존재하지 않는 작업입니다."}), 404
    return jsonify(job)


@app.route("/api/live/start", methods=["POST"])
def api_live_start():
    data = request.get_json(silent=True) or {}
    saved = _load_config()
    if "mic_enabled" in data:
        mic_enabled = _as_bool(data.get("mic_enabled"), True)
    else:
        mic_enabled = _as_bool(saved.get("mic_enabled"), True)
    if "speaker_enabled" in data:
        speaker_enabled = _as_bool(data.get("speaker_enabled"), True)
    elif "include_system_audio" in data:
        speaker_enabled = _as_bool(data.get("include_system_audio"), True)
    else:
        speaker_enabled = _as_bool(saved.get("speaker_enabled"), True)
    if not mic_enabled and not speaker_enabled:
        return jsonify({"error": "마이크와 스피커가 모두 꺼져 있습니다. 설정에서 하나 이상 켜 주세요."}), 400
    num_speakers = data.get("num_speakers")
    num_speakers = int(num_speakers) if num_speakers not in (None, "") else None
    hint_terms = (data.get("hint_terms") or "").strip() or None
    _apply_config_env(saved)
    mic_device = data.get("mic_device")
    if mic_device in (None, ""):
        mic_device = saved.get("mic_device") or None
    speaker_name = data.get("speaker_device") or saved.get("speaker_device") or None

    with _engine_lock:
        if _engine["live_session_id"]:
            return jsonify({"error": "이미 실시간 녹음이 진행 중입니다. 한 번에 하나의 세션만 가능합니다."}), 409
        if _engine["file_job_id"] or not _file_job_queue.empty():
            return jsonify({"error": "파일 처리가 진행 중이라 실시간 녹음을 시작할 수 없습니다. 파일 처리가 끝난 뒤 다시 시도하세요."}), 409
        session_id = uuid.uuid4().hex
        _engine["live_session_id"] = session_id
    state = {"lines": [], "summary": None, "error": None, "lock": threading.Lock()}

    def on_chunk(chunk_lines, all_lines, latest_summary):
        with state["lock"]:
            state["lines"] = [{"start": s, "end": e, "speaker": sp, "text": t} for s, e, sp, t in all_lines]
            if latest_summary:
                state["summary"] = latest_summary

    def on_error(message):
        with state["lock"]:
            state["error"] = message

    session = pipeline.LiveMeetingSession(
        include_system_audio=speaker_enabled,
        capture_mic=mic_enabled,
        mic_device=mic_device,
        speaker_name=speaker_name,
        num_speakers=num_speakers,
        hint_terms=hint_terms,
        on_chunk_processed=on_chunk,
        on_error=on_error,
    )
    with _live_lock:
        _live_sessions[session_id] = {"session": session, "state": state}
    try:
        session.start()
    except Exception as e:
        with _live_lock:
            _live_sessions.pop(session_id, None)
        with _engine_lock:
            if _engine["live_session_id"] == session_id:
                _engine["live_session_id"] = None
        return jsonify({"error": str(e)}), 500

    return jsonify({"session_id": session_id})


@app.route("/api/live/poll/<session_id>")
def api_live_poll(session_id):
    with _live_lock:
        entry = _live_sessions.get(session_id)
    if not entry:
        return jsonify({"error": "세션을 찾을 수 없습니다."}), 404
    with entry["state"]["lock"]:
        payload = {
            "lines": entry["state"]["lines"],
            "summary": entry["state"]["summary"],
            "error": entry["state"]["error"],
        }
    payload["levels"] = entry["session"].get_levels()
    payload["chunk_seconds"] = entry["session"].chunk_seconds
    payload["partial"] = entry["session"].get_partial()
    payload["streaming"] = entry["session"].streaming_available()
    return jsonify(payload)


@app.route("/api/live/stop/<session_id>", methods=["POST"])
def api_live_stop(session_id):
    with _live_lock:
        entry = _live_sessions.get(session_id)
    if not entry:
        return jsonify({"error": "세션을 찾을 수 없습니다."}), 404
    try:
        entry["session"].stop_capture()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    with entry["state"]["lock"]:
        entry["state"]["status"] = "finalizing"
        entry["state"]["progress"] = "전체 녹음 처리 시작. CPU에서는 녹음 시간만큼 또는 그보다 오래 걸릴 수 있습니다."
        entry["state"]["result"] = None

    def worker():
        def progress_cb(text):
            with entry["state"]["lock"]:
                entry["state"]["progress"] = text

        try:
            result = entry["session"].finalize(progress_cb=progress_cb)
            result_json = _result_to_json(result)
            _save_history_entry(result_json)
            with entry["state"]["lock"]:
                entry["state"]["status"] = "done"
                entry["state"]["result"] = result_json
        except Exception as e:
            with entry["state"]["lock"]:
                entry["state"]["status"] = "error"
                entry["state"]["error"] = str(e)
        finally:
            with _engine_lock:
                if _engine["live_session_id"] == session_id:
                    _engine["live_session_id"] = None

    threading.Thread(target=worker, daemon=True, name="live-finalize").start()
    return jsonify({"status": "finalizing", "session_id": session_id})


@app.route("/api/live/finalize/<session_id>")
def api_live_finalize(session_id):
    with _live_lock:
        entry = _live_sessions.get(session_id)
    if not entry:
        return jsonify({"error": "세션을 찾을 수 없습니다."}), 404
    with entry["state"]["lock"]:
        payload = {
            "status": entry["state"].get("status") or "recording",
            "progress": entry["state"].get("progress"),
            "error": entry["state"].get("error"),
            "result": entry["state"].get("result"),
        }
    if payload["status"] in ("done", "error"):
        with _live_lock:
            _live_sessions.pop(session_id, None)
    return jsonify(payload)


@app.route("/api/generate_minutes", methods=["POST"])
def api_generate_minutes():
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    if not pipeline.llm_configured():
        return jsonify({"error": "연결된 LLM이 없습니다 (EXAONE 또는 Ollama를 설정 화면에서 연결하세요)."}), 400
    try:
        minutes = pipeline.generate_minutes(prompt)
        return jsonify({"minutes": minutes})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/pptx", methods=["POST"])
def api_export_pptx():
    minutes_text = request.form.get("minutes_text", "")
    if not minutes_text.strip():
        return jsonify({"error": "회의록 내용이 비어 있습니다."}), 400

    template_path = None
    if "template" in request.files and request.files["template"].filename:
        template_path = os.path.join(UPLOAD_DIR, f"tpl_{uuid.uuid4().hex}.pptx")
        request.files["template"].save(template_path)

    attendees_raw = request.form.get("attendees", "")
    attendees = [a.strip() for a in attendees_raw.split(",") if a.strip()]
    meeting_date = request.form.get("meeting_date", "").strip() or None
    fields = _parse_fields_json(request.form.get("fields"))

    out_path = os.path.join(UPLOAD_DIR, f"out_{uuid.uuid4().hex}.pptx")
    try:
        pipeline.export_to_pptx(
            minutes_text,
            out_path,
            template_path=template_path,
            attendees=attendees,
            meeting_date=meeting_date,
            fields=fields,
        )
        with open(out_path, "rb") as f:
            data = io.BytesIO(f.read())
        data.seek(0)
        return send_file(
            data,
            as_attachment=True,
            download_name="회의록.pptx",
            mimetype="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
    finally:
        for p in (template_path, out_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _parse_fields_json(raw):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


# ----------------------------------------------------------------------
# 회의록 히스토리 (처리 결과 자동 저장/불러오기)
# ----------------------------------------------------------------------

_HEX_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _history_path(entry_id):
    if not entry_id or not _HEX_ID_RE.match(entry_id):
        return None
    return os.path.join(HISTORY_DIR, f"{entry_id}.json")


def _save_history_entry(result_json):
    """처리 완료된 회의록 결과를 자동으로 저장해, 새로고침하거나 나중에 다시
    켜도 지난 회의를 다시 불러올 수 있게 한다. 발화가 하나도 없는 빈 결과는
    저장하지 않는다."""
    if not result_json.get("transcript_lines"):
        return None

    entry_id = uuid.uuid4().hex
    created_at = datetime.now().isoformat(timespec="seconds")
    minutes = result_json.get("minutes") or ""
    first_line = next(
        (line.strip("# ").strip() for line in minutes.splitlines() if line.strip()), ""
    )
    title = first_line[:40] if first_line else f"{created_at.replace('T', ' ')} 회의"

    entry = {"id": entry_id, "created_at": created_at, "title": title, **result_json}
    path = os.path.join(HISTORY_DIR, f"{entry_id}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entry, f, ensure_ascii=False, indent=2)
    except OSError:
        return None
    return entry_id


@app.route("/api/history")
def api_history_list():
    entries = []
    for name in os.listdir(HISTORY_DIR):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(HISTORY_DIR, name), "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        entries.append(
            {
                "id": data.get("id"),
                "created_at": data.get("created_at"),
                "title": data.get("title"),
                "has_minutes": bool(data.get("minutes")),
                "line_count": len(data.get("transcript_lines", [])),
            }
        )
    entries.sort(key=lambda e: e.get("created_at") or "", reverse=True)
    return jsonify({"entries": entries})


@app.route("/api/history/<entry_id>")
def api_history_get(entry_id):
    path = _history_path(entry_id)
    if not path or not os.path.exists(path):
        return jsonify({"error": "찾을 수 없습니다."}), 404
    with open(path, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def api_history_delete(entry_id):
    path = _history_path(entry_id)
    if path and os.path.exists(path):
        os.remove(path)
    return jsonify({"ok": True})


# ----------------------------------------------------------------------
# 참석자 프리셋 (이름 + 평균 피치 저장 — 다음 회의에서 화자 이름 자동 제안용)
# ----------------------------------------------------------------------


def _load_presets():
    if os.path.exists(PRESETS_PATH):
        try:
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_presets(presets):
    with open(PRESETS_PATH, "w", encoding="utf-8") as f:
        json.dump(presets, f, ensure_ascii=False, indent=2)


@app.route("/api/presets", methods=["GET", "POST"])
def api_presets():
    if request.method == "POST":
        data = request.get_json(force=True)
        name = (data.get("name") or "").strip()
        pitch = data.get("avg_pitch")
        if not name or pitch is None:
            return jsonify({"error": "이름과 평균 피치가 필요합니다."}), 400
        try:
            pitch = float(pitch)
        except (TypeError, ValueError):
            return jsonify({"error": "평균 피치 값이 올바르지 않습니다."}), 400

        presets = [p for p in _load_presets() if p.get("name") != name]
        presets.append({"name": name, "avg_pitch": pitch})
        _save_presets(presets)
        return jsonify({"ok": True, "presets": presets})

    return jsonify({"presets": _load_presets()})


@app.route("/api/presets/<name>", methods=["DELETE"])
def api_presets_delete(name):
    presets = [p for p in _load_presets() if p.get("name") != name]
    _save_presets(presets)
    return jsonify({"ok": True})


@app.route("/api/export/pdf", methods=["POST"])
def api_export_pdf():
    minutes_text = request.form.get("minutes_text", "")
    if not minutes_text.strip():
        return jsonify({"error": "회의록 내용이 비어 있습니다."}), 400

    fields = _parse_fields_json(request.form.get("fields"))

    out_path = os.path.join(UPLOAD_DIR, f"out_{uuid.uuid4().hex}.pdf")
    try:
        pipeline.export_to_pdf(minutes_text, out_path, fields=fields)
        with open(out_path, "rb") as f:
            data = io.BytesIO(f.read())
        data.seek(0)
        return send_file(data, as_attachment=True, download_name="회의록.pdf", mimetype="application/pdf")
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5175, debug=False, threaded=True)
