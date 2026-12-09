"""Server web untuk pelanggaran.py. Dijalankan otomatis oleh pelanggaran.py (tidak perlu dijalankan sendiri)."""
import os, re, json, time, threading, logging
import cv2, numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file, abort
from fpdf import FPDF

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FOTO = os.path.join(BASE, "static", "bukti")
F_LOG = os.path.join(BASE, "log_pelanggaran.json")
os.makedirs(DIR_FOTO, exist_ok=True)

app = Flask(__name__, template_folder=BASE, static_folder=os.path.join(BASE, "static"))
logging.getLogger("werkzeug").setLevel(logging.ERROR)
lock = threading.Lock()
state = dict(conf=0.45, running=False, sumber=None)          # dibaca pelanggaran.py tiap frame
CFG = dict(zona=os.path.join(BASE, "koordinat_jalur.json"), nama_jalur=[])
_S = dict(jpeg=None, raw=None, last=0.0, fps=0.0, t=time.time(), wh=(640, 480), zona_baru=False, sumber_baru=None)
SEEN = set()
LOG = json.load(open(F_LOG, encoding="utf-8")) if os.path.exists(F_LOG) else []
TAMPIL = {"car": "Mobil", "motorcycle": "Motor", "bicycle": "Sepeda"}


def nama_tampil(n):
    return TAMPIL.get(str(n).lower(), str(n))


def izin(nama):
    n = nama.lower()
    return "car" if "mobil" in n else "motorcycle" if "motor" in n else "bicycle"


# ---------- dipanggil dari pelanggaran.py ----------
def update_frame(tampilan, mentah=None, terhubung=True):
    now = time.time()
    _S["fps"] = 0.9 * _S["fps"] + 0.1 / max(now - _S["t"], 1e-6); _S["t"] = now
    jpeg = cv2.imencode(".jpg", tampilan, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    with lock:
        _S["jpeg"] = jpeg
        if terhubung and mentah is not None:        # frame asli dari kamera
            _S["raw"], _S["last"] = mentah, now
            _S["wh"] = (mentah.shape[1], mentah.shape[0])


def ambil_sumber_baru():
    b, _S["sumber_baru"] = _S["sumber_baru"], None
    return b


def normal_sumber(s):
    """'192.168.0.191' -> http://172.19.191.13:4747/video ; '1' -> 1 ; URL lengkap dipakai apa adanya."""
    s = str(s).strip()
    if s.isdigit():
        return int(s)
    if s.lower().startswith(("http://", "https://", "rtsp://")):
        return s
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}(:\d+)?", s):
        return f"http://{s if ':' in s else s + ':4747'}/video"
    return s


def lihat(nama_kelas, tid):
    if tid is not None:
        SEEN.add((nama_tampil(nama_kelas), tid))


def ambil_zona_baru():
    b, _S["zona_baru"] = _S["zona_baru"], False
    return b


def tambah_pelanggaran(frame_bukti, jenis, jalur, waktu, file_pdf):
    with lock:
        nid = len(LOG) + 1
        fn = f"{nid:04d}.jpg"
        cv2.imwrite(os.path.join(DIR_FOTO, fn), frame_bukti)
        LOG.append(dict(id=nid, waktu=waktu.strftime("%Y-%m-%d %H:%M:%S"), jenis=nama_tampil(jenis),
                        lajur=jalur.replace("_", " "), seharusnya=nama_tampil(izin(jalur)),
                        foto="/static/bukti/" + fn, pdf=file_pdf))
        json.dump(LOG, open(F_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def mulai(file_zona, folder_pdf, nama_jalur, port=5000, sumber=None):
    state["sumber"] = sumber
    CFG.update(zona=os.path.abspath(file_zona), nama_jalur=list(nama_jalur))
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False),
                     daemon=True).start()
    print(f"[WEB] Dashboard: http://localhost:{port}")


# ---------- route ----------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def gen():
        last = None
        while True:
            j = _S["jpeg"]
            if j is not None and j is not last:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            else:
                time.sleep(0.01)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/snapshot.jpg")
def snapshot():
    with lock:
        fr = _S["raw"]
    if fr is None:
        abort(404)
    return Response(cv2.imencode(".jpg", fr)[1].tobytes(), mimetype="image/jpeg")


@app.route("/api/pelanggaran")
def api_pelanggaran():
    with lock:
        data = list(reversed(LOG))
    return jsonify(
        data=data,
        stats=dict(total_kendaraan=len(SEEN), total_pelanggaran=len(data),
                   pel_mobil=sum(v["jenis"] == "Mobil" for v in data),
                   pel_motor_sepeda=sum(v["jenis"] in ("Motor", "Sepeda") for v in data)),
        status=dict(connected=time.time() - _S["last"] < 3, running=state["running"],
                    fps=round(_S["fps"], 1), conf=state["conf"], sumber=str(state["sumber"])))


@app.route("/api/kontrol", methods=["POST"])
def api_kontrol():
    d = request.get_json(force=True)
    if "running" in d:
        state["running"] = bool(d["running"])
    if "conf" in d:
        state["conf"] = min(0.9, max(0.1, float(d["conf"])))
    return jsonify(ok=True, **state)


@app.route("/api/kamera", methods=["GET", "POST"])
def api_kamera():
    if request.method == "POST":
        mentah = str(request.get_json(force=True).get("sumber", "")).strip()
        if not mentah:
            return jsonify(ok=False, error="Isi IP HP atau nomor kamera"), 400
        s = normal_sumber(mentah)
        state["sumber"], _S["sumber_baru"], _S["last"] = s, s, 0.0   # last=0 -> status jadi Disconnected sampai frame baru masuk
    return jsonify(ok=True, sumber=str(state["sumber"]), connected=time.time() - _S["last"] < 3)


@app.route("/api/lajur", methods=["GET", "POST"])
def api_lajur():
    W, H = _S["wh"]
    if request.method == "POST":
        baru = request.get_json(force=True)["lajur"]
        if len(baru) != len(CFG["nama_jalur"]) or any(len(l["poligon"]) < 3 for l in baru):
            return jsonify(ok=False, error="Setiap lajur butuh minimal 3 titik"), 400
        px = {n: [[int(x * W), int(y * H)] for x, y in l["poligon"]] for n, l in zip(CFG["nama_jalur"], baru)}
        json.dump(px, open(CFG["zona"], "w", encoding="utf-8"))
        _S["zona_baru"] = True
    lama = json.load(open(CFG["zona"], encoding="utf-8")) if os.path.exists(CFG["zona"]) else {}
    lajur = [dict(id=i + 1, nama=n.replace("_", " "), izin=izin(n),
                  poligon=[[round(x / W, 4), round(y / H, 4)] for x, y in lama.get(n, [])])
             for i, n in enumerate(CFG["nama_jalur"])]
    return jsonify(ok=True, lajur=lajur)


@app.route("/pdf/<int:i>")
def pdf_unduh(i):
    v = next((x for x in LOG if x["id"] == i), None)
    if not v or not os.path.exists(v["pdf"]):
        abort(404)
    return send_file(v["pdf"], as_attachment=True, download_name=f"laporan_tilang_{i:04d}.pdf")


@app.route("/pdf_semua")
def pdf_semua():
    jenis = request.args.get("jenis", "Semua")
    data = [v for v in LOG if jenis == "Semua" or v["jenis"] == jenis]
    if not data:
        abort(404, "Belum ada pelanggaran untuk diekspor")
    pdf = FPDF()
    for v in data:
        pdf.add_page(); pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "BUKTI PELANGGARAN JALUR LALU LINTAS", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.set_font("Helvetica", "", 12)
        for k, val in (("No", f"{v['id']:04d}"), ("Waktu", v["waktu"]), ("Jenis Kendaraan", v["jenis"]),
                       ("Lajur Dilanggar", v["lajur"]), ("Lajur Seharusnya", v["seharusnya"])):
            pdf.cell(0, 8, f"{k}: {val}", new_x="LMARGIN", new_y="NEXT")
        foto = os.path.join(BASE, v["foto"].lstrip("/"))
        if os.path.exists(foto):
            pdf.image(foto, w=180)
    out = os.path.join(BASE, "laporan_semua.pdf"); pdf.output(out)
    return send_file(out, as_attachment=True, download_name="laporan_tilang_semua.pdf")