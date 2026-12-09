import cv2
import json
import os
import threading
import time
import numpy as np
from datetime import datetime
from fpdf import FPDF
from ultralytics import YOLO
import web_server  # [WEB] jembatan ke dashboard

# ================= KONFIGURASI UTAMA =================
SOURCE = "http://172.19.191.13:4747/video"  # IP DroidCam Anda
MODEL_PATH = "best.pt"
FOLDER_PELANGGARAN = "bukti_pelanggaran"   # Folder penyimpanan PDF otomatis
FILE_ZONA = "koordinat_jalur.json"         # File penyimpanan titik batas lajur
COOLDOWN_DETIK = 5  # Jeda waktu (detik) agar kendaraan yang sama tidak terfoto berulang-ulang tiap frame
TAMPILKAN_JENDELA = True                   # [WEB] False jika hanya ingin memakai web
WEB_PORT = 5000                            # [WEB]
# CONF_THRESHOLD sekarang diatur dari slider di web (nilai awal 0.45, lihat web_server.py)

# Aturan kendaraan yang DIPERBOLEHKAN di masing-masing lajur
ATURAN_JALUR = {
    "Jalur_1_Mobil_Kiri": ["Mobil"],
    "Jalur_2_Mobil_Tengah": ["Mobil"],
    "Jalur_3_Motor": ["Motor"],
    "Jalur_4_Sepeda_Hijau": ["Sepeda"]
}
# [WEB] Jika nama kelas di best.pt berbahasa Inggris, otomatis diubah ke nama di ATURAN_JALUR
ALIAS = {"car": "Mobil", "motorcycle": "Motor", "bicycle": "Sepeda"}

os.makedirs(FOLDER_PELANGGARAN, exist_ok=True)

# ================= PEMBACA STREAM TANPA LAG =================
class StreamReader:
    """Membaca kamera di thread sendiri; otomatis mencoba menyambung ulang; sumber bisa diganti kapan saja."""
    def __init__(self, src):
        self.src, self.cap = src, None
        self.ret, self.frame = False, None
        self.baru = False
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _tutup(self):
        if self.cap is not None:
            self.cap.release()
        self.cap, self.ret, self.frame = None, False, None

    def ganti(self, src):            # [WEB] dipanggil saat sumber diganti dari dashboard
        self.src, self.baru = src, True

    def _update(self):
        while self.running:
            if self.baru:
                self.baru = False
                self._tutup()
            if self.cap is None or not self.cap.isOpened():
                self.ret = False
                self.cap = cv2.VideoCapture(self.src)
                if not self.cap.isOpened():
                    time.sleep(2)
                    continue
            ok, fr = self.cap.read()
            if ok:
                self.ret, self.frame = True, fr
            else:
                self._tutup()
                time.sleep(1)

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.running = False
        self.thread.join(timeout=3)   # tunggu thread pembaca berhenti sebelum melepas kamera
        self._tutup()

# ================= FUNGSI KALIBRASI ZONA LAJUR =================
def kalibrasi_zona(frame):
    zona_dict = {}
    daftar_jalur = list(ATURAN_JALUR.keys())
    titik_sementara = []

    def klik_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(titik_sementara) < 4:
            titik_sementara.append([x, y])

    cv2.namedWindow("Kalibrasi Jalur")
    cv2.setMouseCallback("Kalibrasi Jalur", klik_mouse)

    for nama_jalur in daftar_jalur:
        titik_sementara.clear()
        while True:
            img_copy = frame.copy()
            for nz, pts in zona_dict.items():
                cv2.polylines(img_copy, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
            for pt in titik_sementara:
                cv2.circle(img_copy, tuple(pt), 5, (0, 0, 255), -1)
            if len(titik_sementara) > 1:
                cv2.polylines(img_copy, [np.array(titik_sementara, np.int32)], False, (0, 255, 255), 2)

            instruksi = f"Klik 4 sudut untuk: {nama_jalur} ({len(titik_sementara)}/4) | R=Reset, ENTER=Lanjut"
            cv2.putText(img_copy, instruksi, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Kalibrasi Jalur", img_copy)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                titik_sementara.clear()
            elif key == 13 and len(titik_sementara) == 4:  # Tombol ENTER
                zona_dict[nama_jalur] = list(titik_sementara)
                break

    cv2.destroyWindow("Kalibrasi Jalur")
    with open(FILE_ZONA, "w") as f:
        json.dump(zona_dict, f)
    print(f"Koordinat jalur disimpan ke {FILE_ZONA}")
    return zona_dict

# ================= FUNGSI PEMBUAT PDF BUKTI TILANG =================
def simpan_bukti_pdf(frame_bukti, jenis_kendaraan, nama_jalur, waktu_kejadian):
    timestamp_file = waktu_kejadian.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    nama_jpg = os.path.join(FOLDER_PELANGGARAN, f"temp_{timestamp_file}.jpg")
    nama_pdf = os.path.join(FOLDER_PELANGGARAN, f"Pelanggaran_{jenis_kendaraan}_{timestamp_file}.pdf")

    cv2.imwrite(nama_jpg, frame_bukti)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "BUKTI PELANGGARAN JALUR LALU LINTAS", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, f"Waktu Kejadian   : {waktu_kejadian.strftime('%d-%m-%Y %H:%M:%S')}", ln=True)
    pdf.cell(0, 8, f"Jenis Kendaraan  : {jenis_kendaraan}", ln=True)
    pdf.cell(0, 8, f"Lokasi Pelanggaran: {nama_jalur} (Jalur Terlarang)", ln=True)
    pdf.ln(5)

    pdf.image(nama_jpg, x=15, w=180)
    pdf.output(nama_pdf)

    if os.path.exists(nama_jpg):
        os.remove(nama_jpg)
    print(f"[PDF TERSIMPAN] {nama_pdf}")
    # [WEB] kirim data pelanggaran ke dashboard
    web_server.tambah_pelanggaran(frame_bukti, jenis_kendaraan, nama_jalur, waktu_kejadian, os.path.abspath(nama_pdf))

# ================= PROGRAM UTAMA =================
print("Memuat model YOLO...")
model = YOLO(MODEL_PATH)
web_server.mulai(FILE_ZONA, FOLDER_PELANGGARAN, list(ATURAN_JALUR), port=WEB_PORT, sumber=SOURCE)  # [WEB]
stream = StreamReader(SOURCE)
print("Kamera belum tentu terhubung. Sambungkan/ganti kamera lewat kolom 'Hubungkan Kamera' di dashboard.")

# Muat koordinat jalur jika sudah pernah dikalibrasi, atau mulai kalibrasi baru
if os.path.exists(FILE_ZONA):
    with open(FILE_ZONA, "r") as f:
        zona_jalur = json.load(f)
    print("Memuat koordinat jalur tersimpan. Tekan 'c' saat video berjalan jika ingin kalibrasi ulang.")
else:
    zona_jalur = {}
    print("Belum ada koordinat_jalur.json. Klik 'Kalibrasi 4 Lajur' di dashboard, atau tekan 'c' di jendela video.")

waktu_terakhir_tilang = {}  # Menyimpan waktu terakhir pelanggaran per (kendaraan, jalur)

print("Sistem pengawasan jalur aktif! Tekan 'q' untuk keluar, 'c' untuk kalibrasi ulang jalur.")
print("Buka dashboard lalu klik 'Start Monitoring' agar deteksi berjalan.")

while True:
    # [WEB] ganti sumber kamera dari dashboard
    sumber_baru = web_server.ambil_sumber_baru()
    if sumber_baru is not None:
        print("Mengganti sumber kamera ke:", sumber_baru)
        stream.ganti(sumber_baru)

    ret, frame = stream.read()
    if not ret or frame is None:
        kosong = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(kosong, "Menunggu kamera...", (160, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(kosong, str(stream.src)[:60], (20, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        web_server.update_frame(kosong, None, terhubung=False)
        if TAMPILKAN_JENDELA:
            cv2.imshow("Sistem Deteksi Pelanggaran Jalur", kosong)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
        else:
            time.sleep(0.03)
        continue

    # [WEB] jika lajur diubah lewat tombol Kalibrasi di web, muat ulang
    if web_server.ambil_zona_baru():
        with open(FILE_ZONA, "r") as f:
            zona_jalur = json.load(f)

    tampilan = frame.copy()

    # Gambar garis batas lajur pada layar
    for nama_jalur, pts in zona_jalur.items():
        poly = np.array(pts, np.int32)
        cv2.polylines(tampilan, [poly], True, (255, 200, 0), 2)
        cv2.putText(tampilan, nama_jalur, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

    # [WEB] deteksi hanya berjalan saat tombol Start Monitoring aktif; confidence dari slider web
    if web_server.state["running"]:
        results = model.track(frame, imgsz=640, conf=web_server.state["conf"], persist=True,
                              tracker="bytetrack.yaml", verbose=False)
        boxes = results[0].boxes
    else:
        boxes = []

    for box in boxes:
        cls_id = int(box.cls[0])
        nama_kelas = ALIAS.get(str(model.names[cls_id]).lower(), model.names[cls_id])  # [WEB]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        web_server.lihat(nama_kelas, int(box.id[0]) if box.id is not None else None)  # [WEB]

        # Titik tengah bawah kendaraan (posisi roda menyentuh aspal)
        titik_roda = (int((x1 + x2) / 2), int(y2 - (y2 - y1) * 0.15))

        status_melanggar = False
        jalur_pelanggaran = ""

        for nama_jalur, pts in zona_jalur.items():
            poly = np.array(pts, np.int32)
            di_dalam = cv2.pointPolygonTest(poly, titik_roda, False)
            if di_dalam >= 0:
                if nama_kelas not in ATURAN_JALUR[nama_jalur]:
                    status_melanggar = True
                    jalur_pelanggaran = nama_jalur
                break

        if status_melanggar:
            warna = (0, 0, 255)
            label = f"PELANGGARAN: {nama_kelas} di {jalur_pelanggaran}"
        else:
            warna = (0, 255, 0)
            label = f"{nama_kelas} ({conf:.2f})"

        cv2.rectangle(tampilan, (x1, y1), (x2, y2), warna, 2)
        cv2.circle(tampilan, titik_roda, 4, warna, -1)
        cv2.putText(tampilan, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)

        if status_melanggar:
            kunci = (nama_kelas, jalur_pelanggaran)
            sekarang = time.time()
            if sekarang - waktu_terakhir_tilang.get(kunci, 0) > COOLDOWN_DETIK:
                waktu_terakhir_tilang[kunci] = sekarang
                threading.Thread(
                    target=simpan_bukti_pdf,
                    args=(tampilan.copy(), nama_kelas, jalur_pelanggaran, datetime.now()),
                    daemon=True
                ).start()

    web_server.update_frame(tampilan, frame)  # [WEB] kirim frame ke dashboard

    if TAMPILKAN_JENDELA:
        cv2.imshow("Sistem Deteksi Pelanggaran Jalur", tampilan)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            zona_jalur = kalibrasi_zona(frame)
    else:
        time.sleep(0.005)

stream.stop()
cv2.destroyAllWindows()