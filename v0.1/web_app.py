import io
import json
import os
import re
import threading
import uuid
from datetime import datetime

import pipeline
from flask import Flask, jsonify, request, send_file, send_from_directory

app = Flask(__name__, static_folder="web_static", static_url_path="/static")

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "web_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

HISTORY_DIR = os.path.join(BASE_DIR, "meeting_history")
os.makedirs(HISTORY_DIR, exist_ok=True)
PRESETS_PATH = os.path.join(BASE_DIR, "speaker_presets.json")

_jobs = {}
_jobs_lock = threading.Lock()

_live_sessions = {}
_live_lock = threading.Lock()

_device_tests = {}
_device_tests_lock = threading.Lock()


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
    }


@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "web_templates"), "index.html")


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        data = request.get_json(force=True)
        config = {
            "exaone_api_url": data.get("exaone_api_url", "").strip(),
            "exaone_api_key": data.get("exaone_api_key", "").strip(),
            "ollama_host": data.get("ollama_host", "").strip(),
            "ollama_model": data.get("ollama_model", "").strip(),
            "mic_device": data.get("mic_device", "").strip(),
            "speaker_device": data.get("speaker_device", "").strip(),
        }
        _save_config(config)
        _apply_config_env(config)
        return jsonify({"ok": True})

    config = _load_config()
    _apply_config_env(config)
    return jsonify(config)


def _set_or_clear_env(env_key, config, config_key):
    """설정 화면에서 값을 지우고 저장하면 환경변수도 함께 지운다.
    (안 지우면 EXAONE/Ollama 설정을 비워도 서버가 켜져 있는 동안은 이전 값이
    계속 적용된 상태로 남는다.) 단, 설정 파일 자체에 해당 항목이 없는 경우
    (최초 실행 등)는 건드리지 않는다 — pipeline.py의 Ollama 기본값(setdefault)이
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
    host = request.args.get("host") or None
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
        _device_tests[test_id] = tester
    return jsonify({"test_id": test_id})


@app.route("/api/devices/test/poll/<test_id>")
def api_devices_test_poll(test_id):
    with _device_tests_lock:
        tester = _device_tests.get(test_id)
    if not tester:
        return jsonify({"error": "테스트 세션을 찾을 수 없습니다."}), 404
    return jsonify(tester.get_level())


@app.route("/api/devices/test/stop/<test_id>", methods=["POST"])
def api_devices_test_stop(test_id):
    with _device_tests_lock:
        tester = _device_tests.pop(test_id, None)
    if tester:
        tester.stop()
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
        _device_tests[test_id] = tester
    return jsonify({"test_id": test_id})


@app.route("/api/devices/record_playback/status/<test_id>")
def api_record_playback_status(test_id):
    with _device_tests_lock:
        tester = _device_tests.get(test_id)
    if not tester:
        return jsonify({"error": "테스트 세션을 찾을 수 없습니다."}), 404
    return jsonify(tester.get_status())


@app.route("/api/process", methods=["POST"])
def api_process():
    if "file" not in request.files:
        return jsonify({"error": "파일이 없습니다."}), 400

    upload = request.files["file"]
    num_speakers = request.form.get("num_speakers")
    num_speakers = int(num_speakers) if num_speakers not in (None, "") else None
    hint_terms = (request.form.get("hint_terms") or "").strip() or None

    job_id = uuid.uuid4().hex
    save_path = os.path.join(UPLOAD_DIR, f"{job_id}_{upload.filename}")
    upload.save(save_path)

    with _jobs_lock:
        _jobs[job_id] = {"status": "running", "progress": "대기 중...", "result": None, "error": None}

    def worker():
        def progress_cb(text):
            with _jobs_lock:
                _jobs[job_id]["progress"] = text

        try:
            result = pipeline.process_audio_file(
                save_path, progress_cb=progress_cb, num_speakers=num_speakers, hint_terms=hint_terms
            )
            result_json = _result_to_json(result)
            _save_history_entry(result_json)
            with _jobs_lock:
                _jobs[job_id]["status"] = "done"
                _jobs[job_id]["result"] = result_json
        except Exception as e:
            with _jobs_lock:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"] = str(e)
        finally:
            try:
                os.remove(save_path)
            except OSError:
                pass

    threading.Thread(target=worker, daemon=True).start()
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
    include_system_audio = bool(data.get("include_system_audio", False))
    num_speakers = data.get("num_speakers")
    num_speakers = int(num_speakers) if num_speakers not in (None, "") else None
    hint_terms = (data.get("hint_terms") or "").strip() or None

    session_id = uuid.uuid4().hex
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
        chunk_seconds=6,
        include_system_audio=include_system_audio,
        num_speakers=num_speakers,
        hint_terms=hint_terms,
        on_chunk_processed=on_chunk,
        on_error=on_error,
    )
    with _live_lock:
        _live_sessions[session_id] = {"session": session, "state": state}
    session.start()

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
    return jsonify(payload)


@app.route("/api/live/stop/<session_id>", methods=["POST"])
def api_live_stop(session_id):
    with _live_lock:
        entry = _live_sessions.pop(session_id, None)
    if not entry:
        return jsonify({"error": "세션을 찾을 수 없습니다."}), 404
    result = entry["session"].stop()
    result_json = _result_to_json(result)
    _save_history_entry(result_json)
    return jsonify(result_json)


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
