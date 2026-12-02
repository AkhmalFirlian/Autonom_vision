import cv2
import numpy as np
import time
import serial

# =========================================================
# KONFIGURASI
# =========================================================
# --- Kamera ---
CAMERA_INDEX = 1                 # 0 = webcam laptop, 1 = USB eksternal (tergantung perangkat)
FRAME_W, FRAME_H = 640, 480      # spek kamera

# --- Serial ke Arduino MASTER ---
USE_SERIAL = True                # False -> uji deteksi saja tanpa Arduino
SERIAL_PORT = "COM3"             # port Arduino master (tutup Serial Monitor Arduino IDE!)
BAUDRATE = 115200                # harus sama dengan Serial.begin() di master
SEND_INTERVAL = 0.1              # detik (10 Hz). Mega menganggap data basi setelah 500 ms
RECONNECT_INTERVAL = 2.0         # detik, coba sambung ulang bila serial putus

# Protokol ke master (sama dengan code 2): tiap SEND_INTERVAL dikirim SATU baris
# berisi nilai error (px), mis. "-45\n". Master/Mega yang memutuskan arah dan besar belok.
#
# Arduino dikalibrasi untuk error pada frame 1280 px. Karena frame di sini 640 px,
# error dikalikan ERROR_SCALE supaya setara skala 1280 px (deadband 15 px, AUTO_GAIN).
ERROR_SCALE = 1280.0 / FRAME_W
ERROR_LIMIT = 999                # px, error dipotong ke rentang -999..999 sebelum dikirim
TURN_THRESHOLD = 15              # px (skala terkirim), hanya untuk teks di layar

# --- ROI ---
#   "none"    : tanpa ROI, seluruh frame dipakai
#   "horizon" : ROI persegi sederhana, bagian atas (langit/gedung) dibuang
#   "polygon" : ROI trapesium (proporsional terhadap ukuran frame)
ROI_MODE = "polygon"
HORIZON_RATIO = 0.5              # mode "horizon": buang 50% bagian atas frame
POLYGON_RATIO = [                # (x/lebar, y/tinggi): kiri-bawah, kanan-bawah, kanan-atas, kiri-atas
    (-0.20, 1.00),               # x negatif = di luar frame (sengaja, supaya marka kiri tidak terpotong)
    (1.10, 1.00),
    (0.65, 0.45),
    (0.37, 0.45),
]
ROI_FALLBACK = True              # True -> jika ROI menghasilkan <2 garis, coba ulang hanya dengan membuang langit

# --- Deteksi tepi & garis ---
HOUGH_THRESHOLD = 50
HOUGH_MIN_LINE = 15
HOUGH_MAX_GAP = 20               # 60 untuk 1280 px -> 30 untuk 640 px
MIN_ABS_SLOPE = 0.5              # buang garis yang terlalu landai (horizontal)
LANE_END_RATIO = 0.6             # ujung atas garis hijau berada di 60% tinggi frame

# --- Pusat kamera & smoothing ---
CENTER_OFFSET = 0                # geser titik tengah kamera (px), + ke kanan
SMOOTH_ALPHA = 0.5               # 1.0 = tanpa smoothing (dipakai saat error kecil)
SMOOTH_ALPHA_FAST = 0.9          # alpha saat error melompat jauh (respons lebih cepat)
SMOOTH_JUMP_PX = 80              # selisih error (px, frame 640) yang dianggap lompatan

# --- Single-line & hold (lane tetap diikuti walau 1 marka hilang) ---
LANE_WIDTH_ALPHA = 0.10          # kecepatan belajar lebar lane (0.1 = halus)
LANE_WIDTH_MIN_RATIO = 0.6       # tolak lebar baru < 0.6x lebar tersimpan
LANE_WIDTH_MAX_RATIO = 1.4       # tolak lebar baru > 1.4x lebar tersimpan
HOLD_SECONDS = 0.3               # tahan error terakhir saat lane hilang (detik)

# --- Segmentasi warna kuning (tahan pantulan lantai mengkilap) ---
USE_COLOR_LANE = True            # True -> warna kuning jadi sumber utama, Hough cadangan
YELLOW_LO = (12, 60, 50)         # HSV bawah: H 0-179, S 0-255, V 0-255 (kalibrasi bila perlu)
YELLOW_HI = (40, 255, 255)       # HSV atas
COLOR_BAND_PX = 6                # tebal pita baris ukur (px), total +/-COLOR_BAND_PX
COLOR_MIN_MARK_PX = 3            # lebar minimal marka di baris ukur (px)
COLOR_VERIFY_PX = 25             # jendela vertikal uji kesinambungan (px)
COLOR_VERTICAL_RATIO = 0.6       # minimal fraksi baris berisi kuning di jendela itu
COLOR_MATCH_TOL_RATIO = 0.30     # toleransi geser marka dari prediksi (x lebar lane)
COLOR_PAIR_MIN_RATIO = 0.55      # lebar pasangan minimal (x lebar lane tersimpan)
COLOR_PAIR_MAX_RATIO = 1.50      # lebar pasangan maksimal (x lebar lane tersimpan)

SHOW_DEBUG_WINDOWS = False       # True -> tampilkan juga window Grayscale, Blur, Canny, ROI
PRINT_MASTER_REPLY = False       # True -> tampilkan balasan master di terminal

LABELS = {'0': "LURUS", '1': "KIRI", '2': "KANAN"}


# =========================================================
# SERIAL
# =========================================================
ser = None
last_send_time = 0.0
last_sent_error = None
next_reconnect = 0.0


def open_serial(wait_reset=True):
    global ser
    try:
        ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0)
        if wait_reset:
            time.sleep(2)   # tunggu Arduino reset
        print(f"Serial terhubung: {SERIAL_PORT}")
        return True
    except (serial.SerialException, OSError) as e:
        print(f"[PERINGATAN] Gagal membuka {SERIAL_PORT}: {e}")
        ser = None
        return False


def serial_lost(e):
    global ser
    print(f"[PERINGATAN] Serial terputus: {e}")
    try:
        if ser is not None:
            ser.close()
    except Exception:
        pass
    ser = None


def try_reconnect():
    global next_reconnect
    if not USE_SERIAL or ser is not None:
        return
    now = time.time()
    if now >= next_reconnect:
        next_reconnect = now + RECONNECT_INTERVAL
        open_serial(wait_reset=False)


def _write_error(error):
    global last_sent_error
    e = int(max(-ERROR_LIMIT, min(ERROR_LIMIT, error)))
    try:
        ser.write(f"{e}\n".encode())
        last_sent_error = e
        return True
    except (serial.SerialException, OSError) as ex:
        serial_lost(ex)
        return False


def send_command(error):
    """Kirim error (px) ke master sebagai satu baris, mis. '-45\\n' (dibatasi SEND_INTERVAL)."""
    global last_send_time
    if ser is None:
        return
    now = time.time()
    if now - last_send_time >= SEND_INTERVAL:
        if _write_error(error):
            last_send_time = now


def send_now(error):
    """Kirim langsung tanpa pembatasan interval (pause / keluar)."""
    if ser is None:
        return
    _write_error(error)


def drain_serial():
    """Kosongkan buffer balasan master."""
    if ser is None:
        return
    try:
        if ser.in_waiting:
            msg = ser.read(ser.in_waiting).decode(errors="ignore")
            if PRINT_MASTER_REPLY and msg.strip():
                print("[MASTER]", msg.strip())
    except (serial.SerialException, OSError) as e:
        serial_lost(e)


if USE_SERIAL:
    if not open_serial():
        print("Lanjut tanpa kirim perintah ke Arduino (akan dicoba menyambung ulang).")


# =========================================================
# PELACAKAN LANE (lintas frame)
# =========================================================
lane_width = None        # lebar lane (px) di baris ukur, dipelajari saat 2 garis terlihat
lane_center_est = None   # prediksi lane center (px) dari frame valid terakhir
last_valid_error = 0     # error terakhir yang valid, untuk hold saat lane hilang
last_valid_time = 0.0


# =========================================================
# DETEKSI MARKA
# =========================================================
def apply_roi(edges):
    """Terapkan ROI sesuai ROI_MODE. Mode 'none' mengembalikan citra apa adanya."""
    if ROI_MODE == "none":
        return edges

    h, w = edges.shape[:2]
    mask = np.zeros_like(edges)

    if ROI_MODE == "horizon":
        mask[int(h * HORIZON_RATIO):, :] = 255
    elif ROI_MODE == "polygon":
        pts = np.array([[(int(x * w), int(y * h)) for x, y in POLYGON_RATIO]], np.int32)
        cv2.fillPoly(mask, pts, 255)
    else:
        return edges

    return cv2.bitwise_and(edges, mask)


def draw_roi_outline(image):
    """Gambar garis kuning batas ROI supaya mudah disetel."""
    h, w = image.shape[:2]
    if ROI_MODE == "polygon":
        pts = np.array([(int(x * w), int(y * h)) for x, y in POLYGON_RATIO], np.int32)
        cv2.polylines(image, [pts], True, (0, 255, 255), 1)
    elif ROI_MODE == "horizon":
        y = int(h * HORIZON_RATIO)
        cv2.line(image, (0, y), (w, y), (0, 255, 255), 1)


def make_coordinates(image, line_parameters):
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1 * LANE_END_RATIO)
    if slope == 0:
        slope = 0.1
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return [x1, y1, x2, y2]


def x_at_row(line, y):
    """Posisi x sebuah garis (ekstrapolasi) pada baris y tertentu."""
    if line is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in line]
    if y1 == y2:
        return x2
    return x1 + (y - y1) * (x2 - x1) / (y2 - y1)


def identify_side(x):
    """Tentukan sisi satu garis ('left'/'right') dari prediksi lane center."""
    if lane_width is None or lane_center_est is None:
        return "left" if x < FRAME_W / 2 else "right"   # belum ada riwayat
    d_left = abs(x - (lane_center_est - lane_width / 2.0))
    d_right = abs(x - (lane_center_est + lane_width / 2.0))
    return "left" if d_left <= d_right else "right"


def yellow_mask(image):
    """Mask HSV untuk marka kuning; None bila warna kuning tidak terdeteksi."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LO, YELLOW_HI)
    if cv2.countNonZero(mask) < 200:
        return None                  # tidak ada kuning -> biarkan Hough bekerja
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return mask


def color_row_marks(mask, y_ref, expect_left=None, expect_right=None, width_ref=None):
    """
    Posisi x marka kiri/kanan dari mask kuning di sekitar baris ukur.

    Pengaman:
      - kesinambungan vertikal: bercak/refleksi pendek dibuang;
      - gerbang waktu: pasangan dipilih yang paling dekat dengan prediksi;
      - kewajaran lebar: lebar pasangan harus dekat dengan lebar lane tersimpan.
    """
    h, w = mask.shape[:2]
    y0 = max(0, y_ref - COLOR_BAND_PX)
    y1 = min(h, y_ref + COLOR_BAND_PX + 1)
    xs = np.flatnonzero(mask[y0:y1, :].any(axis=0))
    if xs.size == 0:
        return None, None

    gap = max(14, int(0.04 * w))     # celah pemisah antar cluster (ketat, anti-nyambung)
    groups = []
    start = prev = xs[0]
    for x in xs[1:]:
        if x - prev > gap:
            groups.append((start, prev))
            start = x
        prev = x
    groups.append((start, prev))
    groups = [(a, b) for a, b in groups if (b - a + 1) >= COLOR_MIN_MARK_PX]
    if not groups:
        return None, None

    # --- kesinambungan vertikal: marka memanjang, refleksi biasanya bercak ---
    v0 = max(0, y_ref - COLOR_VERIFY_PX)
    v1 = min(h, y_ref + COLOR_VERIFY_PX + 1)
    band_v = mask[v0:v1, :]
    rows_v = max(1, band_v.shape[0])
    dx = int(0.05 * w)
    centers = []
    for a, b in groups:
        lo = max(0, a - dx)
        hi = min(w, b + dx + 1)
        presence = float(band_v[:, lo:hi].any(axis=1).mean())
        if presence >= COLOR_VERTICAL_RATIO:
            centers.append((a + b) / 2.0)
    if not centers:
        return None, None

    # --- tanpa prediksi: pakai cluster paling kiri & paling kanan ---
    if expect_left is None or expect_right is None or not width_ref:
        if len(centers) == 1:
            return centers[0], None
        return centers[0], centers[-1]

    # --- pilih pasangan yang paling masuk akal (gerbang waktu + lebar) ---
    expect_mid = (expect_left + expect_right) / 2.0
    best = None
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            span = centers[j] - centers[i]
            if not (COLOR_PAIR_MIN_RATIO * width_ref <= span <= COLOR_PAIR_MAX_RATIO * width_ref):
                continue
            mid = (centers[i] + centers[j]) / 2.0
            score = abs(span - width_ref) + 0.5 * abs(mid - expect_mid)
            if best is None or score < best[0]:
                best = (score, centers[i], centers[j])

    tol = COLOR_MATCH_TOL_RATIO * width_ref
    if best is not None and abs(best[1] - expect_left) <= tol and abs(best[2] - expect_right) <= tol:
        return best[1], best[2]

    # --- pasangan tidak yakin: coba satu sisi saja (mode single-line) ---
    c = min(centers, key=lambda v: min(abs(v - expect_left), abs(v - expect_right)))
    if abs(c - expect_left) <= abs(c - expect_right):
        return (c if abs(c - expect_left) <= tol else None), None
    return None, (c if abs(c - expect_right) <= tol else None)


def mark_to_line(x, y_bottom, y_top):
    """Garis bantu vertikal di posisi x, supaya logika lane bisa dipakai apa adanya."""
    return [int(round(x)), y_bottom, int(round(x)), y_top]


def average_slope_intercept(image, lines):
    """
    Kelompokkan segmen Hough menjadi satu garis kiri dan satu garis kanan.

    Klasifikasi memakai posisi x di baris BAWAH frame (bukan tanda slope dan
    bukan syarat paruh layar), supaya garis tidak dibuang saat mobil miring.
    Pemisah cluster diambil dari celah terbesar antar kandidat.

    Return: (left_line, right_line); masing-masing bisa None.
    """
    if lines is None:
        return None, None

    h, w = image.shape[:2]
    candidates = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x1 == x2:
            continue          # garis vertikal sempurna, polyfit tidak stabil
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)

        if abs(slope) < MIN_ABS_SLOPE:
            continue          # buang garis terlalu landai (nat paving, dll)

        x_bottom = (h - intercept) / slope
        candidates.append((x_bottom, slope, intercept))

    if not candidates:
        return None, None

    candidates.sort(key=lambda c: c[0])

    # Celah terbesar = pemisah antara marka kiri dan kanan
    split = None
    biggest_gap = 0.0
    for i in range(len(candidates) - 1):
        gap = candidates[i + 1][0] - candidates[i][0]
        if gap > biggest_gap:
            biggest_gap = gap
            split = i + 1

    if split is None or biggest_gap < 0.10 * w:
        # semua segmen jatuh di satu marka -> satu garis saja
        params = np.mean([(c[1], c[2]) for c in candidates], axis=0)
        return make_coordinates(image, params), None

    left = np.mean([(c[1], c[2]) for c in candidates[:split]], axis=0)
    right = np.mean([(c[1], c[2]) for c in candidates[split:]], axis=0)
    return make_coordinates(image, left), make_coordinates(image, right)


# =========================================================
# BUKA KAMERA
# =========================================================
cap = None
for api, api_name in ((cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "ANY")):
    trial = cv2.VideoCapture(CAMERA_INDEX, api)
    if trial.isOpened():
        ok, test_frame = trial.read()          # baca dulu untuk memastikan kamera benar-benar aktif
        if ok:
            cap = trial
            print(f"Kamera index {CAMERA_INDEX} terbuka (backend {api_name}), "
                  f"resolusi asli {test_frame.shape[1]}x{test_frame.shape[0]}.")
            break
    trial.release()

if cap is None:
    print(f"[ERROR] Kamera index {CAMERA_INDEX} tidak bisa dibuka dengan backend apa pun.")
    print("Jalankan camera_scan.py untuk mencari index kamera yang benar.")
    if ser is not None:
        send_now(0)
        ser.close()
    raise SystemExit

print("\n--- Kontrol ---")
print("[Spasi] Pause / Resume (error 0 dikirim saat pause)")
print("[s]     Tampilkan / Sembunyikan garis panduan")
print("[r]     Tampilkan / Sembunyikan garis batas ROI")
print("[w]     Reset lebar lane (W)")
print("[q]     Keluar")
print(f"ROI_MODE = {ROI_MODE} | ERROR_SCALE = {ERROR_SCALE:.2f}\n")

paused = False
show_guides = True
show_roi_outline = True
last_combo = None

smoothed_error = 0.0
prev_cmd = None
prev_log_time = 0.0

try:
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            if paused:
                send_now(0)
        elif key == ord('s'):
            show_guides = not show_guides
        elif key == ord('r'):
            show_roi_outline = not show_roi_outline
        elif key == ord('w'):
            lane_width = None          # lupakan lebar lane, akan dipelajari lagi dari 2 garis
            print("[INFO] Lebar lane (W) direset - belajar ulang dari 2 garis.")

        try_reconnect()

        if paused:
            send_command(0)              # keepalive: tetap kirim 0 supaya Mega tidak timeout
            if last_combo is not None:
                cv2.imshow("Lane Following", last_combo)
            drain_serial()
            time.sleep(0.02)
            continue

        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            print("\nGagal membaca frame dari kamera (kamera terputus?).")
            send_now(0)     # kamera putus -> roda langsung lurus
            break

        image = cv2.resize(frame, (FRAME_W, FRAME_H))
        h, w = image.shape[:2]
        y_ref = int(h * LANE_END_RATIO)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)

        high_thresh, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        batas_atas = high_thresh * 2.0
        low_thresh = 0.5 * high_thresh
        batas_bawah = low_thresh * 1.5
        canny = cv2.Canny(blur, batas_bawah, batas_atas)

        mask_yellow = yellow_mask(image) if USE_COLOR_LANE else None
        canny_lines = canny
        if mask_yellow is not None:
            gate = cv2.dilate(mask_yellow, np.ones((9, 9), np.uint8))
            canny_lines = cv2.bitwise_and(canny, gate)     # buang tepi glare/nat keramik

        roi = apply_roi(canny_lines)
        lines = cv2.HoughLinesP(roi, 2, np.pi / 180, HOUGH_THRESHOLD,
                                minLineLength=HOUGH_MIN_LINE, maxLineGap=HOUGH_MAX_GAP)
        h_left, h_right = average_slope_intercept(image, lines)

        # Warna kuning jadi sumber utama; Hough hanya cadangan
        c_left = c_right = None
        if mask_yellow is not None:
            expect_left = expect_right = None
            if lane_width is not None and lane_center_est is not None:
                expect_left = lane_center_est - lane_width / 2.0
                expect_right = lane_center_est + lane_width / 2.0
            c_left, c_right = color_row_marks(mask_yellow, y_ref,
                                              expect_left, expect_right, lane_width)

        color_found = int(c_left is not None) + int(c_right is not None)
        if c_left is not None and c_right is not None:
            left_line = mark_to_line(c_left, h, y_ref)
            right_line = mark_to_line(c_right, h, y_ref)
            src = "C"
        elif color_found == 1:
            left_line = mark_to_line(c_left, h, y_ref) if c_left is not None else None
            right_line = mark_to_line(c_right, h, y_ref) if c_right is not None else None
            src = "C"
        else:
            left_line, right_line = h_left, h_right
            src = "H"

        used_fallback = False
        detected = int(left_line is not None) + int(right_line is not None)
        if ROI_FALLBACK and ROI_MODE != "none" and detected < 2 and color_found == 0:
            edges_fb = canny.copy()
            edges_fb[:int(h * HORIZON_RATIO), :] = 0       # buang bagian langit saja
            lines_fb = cv2.HoughLinesP(edges_fb, 1, np.pi / 180, HOUGH_THRESHOLD,
                                       minLineLength=HOUGH_MIN_LINE, maxLineGap=HOUGH_MAX_GAP)
            fb_left, fb_right = average_slope_intercept(image, lines_fb)
            if fb_left is not None and fb_right is not None:
                left_line, right_line = fb_left, fb_right
                src = "H"
                used_fallback = True

        line_image = np.zeros_like(image)
        center_x = (w // 2) + CENTER_OFFSET

        for line in (left_line, right_line):
            if line is not None:
                x1, y1, x2, y2 = [int(v) for v in line]
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 3)

        lane_center = None
        mode = "NO LANE"

        if left_line is not None and right_line is not None:
            # --- dua garis: titik tengah koridor + belajar lebar lane ---
            xl = x_at_row(left_line, y_ref)
            xr = x_at_row(right_line, y_ref)
            w_now = xr - xl

            if w_now > 0:
                lane_center = (xl + xr) / 2.0
                mode = f"2 LINES [{src}]"

                if lane_width is None:
                    lane_width = w_now
                elif LANE_WIDTH_MIN_RATIO * lane_width < w_now < LANE_WIDTH_MAX_RATIO * lane_width:
                    lane_width = (1 - LANE_WIDTH_ALPHA) * lane_width + LANE_WIDTH_ALPHA * w_now
            else:
                mode = f"2 LINES (X) [{src}]"      # garis saling silang, jangan dipakai

        elif left_line is not None or right_line is not None:
            # --- satu garis: rekonstruksi lane center dari lebar lane tersimpan ---
            line = left_line if left_line is not None else right_line
            x = x_at_row(line, y_ref)
            side = identify_side(x)

            if lane_width is not None:
                lane_center = x + lane_width / 2.0 if side == "left" else x - lane_width / 2.0
                mode = f"1 LINE ({'L' if side == 'left' else 'R'}) [{src}]"
            else:
                mode = f"1 LINE (W?) [{src}]"      # lebar lane belum pernah terukur

        if lane_center is not None:
            raw_error = lane_center - center_x
            jump = abs(raw_error - smoothed_error)
            alpha = SMOOTH_ALPHA_FAST if jump > SMOOTH_JUMP_PX else SMOOTH_ALPHA
            smoothed_error = alpha * raw_error + (1 - alpha) * smoothed_error
            lane_error = int(round(smoothed_error * ERROR_SCALE))

            lane_center_est = lane_center
            last_valid_error = lane_error
            last_valid_time = time.time()

            if show_guides:
                y_top = int(h * 0.55)
                y_mid = int(h * 0.76)
                lane_cx = int(round(lane_center))
                cv2.line(line_image, (lane_cx, y_top), (lane_cx, h), (255, 0, 0), 3)
                cv2.line(line_image, (center_x, y_top), (center_x, h), (0, 0, 255), 3)
                cv2.line(line_image, (center_x, y_mid), (lane_cx, y_mid), (0, 255, 255), 2)
        else:
            # --- tidak ada lane: tahan error terakhir, lalu luruh ke 0 ---
            elapsed = time.time() - last_valid_time if last_valid_time else 1e9
            if elapsed <= HOLD_SECONDS:
                lane_error = int(round(last_valid_error * (1.0 - elapsed / HOLD_SECONDS)))
                mode += " | HOLD"
            else:
                lane_error = 0
                smoothed_error = 0.0

        if lane_error < -TURN_THRESHOLD:
            text = "TURN LEFT"
        elif lane_error > TURN_THRESHOLD:
            text = "TURN RIGHT"
        else:
            text = "STRAIGHT"

        cmd = {"TURN LEFT": '1', "TURN RIGHT": '2'}.get(text, '0')   # hanya untuk tampilan terminal

        # --- Kirim error ke Arduino master (selalu, tiap SEND_INTERVAL) ---
        send_command(lane_error)
        drain_serial()

        # --- Terminal: cetak hanya saat keputusan berubah ---
        if cmd != prev_cmd:
            print(f"{LABELS[cmd]} | {text} | error {lane_error} px | {mode}")
            prev_cmd = cmd

        # --- Tampilan ---
        proc_time = (time.time() - start_time) * 1000
        if proc_time > 400 and time.time() - prev_log_time > 2:
            print(f"[PERINGATAN] Proses lambat ({proc_time:.0f} ms), Mega timeout di 500 ms")
            prev_log_time = time.time()

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, text, (15, 30), font, 0.8, (0, 255, 255), 2)
        cv2.putText(image, f"Error: {lane_error} px (skala 1280) | {mode}", (15, 58), font, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f"Proc: {proc_time:.1f} ms | W: {int(lane_width) if lane_width else '-'} px", (15, 80), font, 0.5, (255, 150, 0), 1)
        serial_status = "ON" if ser is not None else "OFF"
        sent = "-" if last_sent_error is None else str(last_sent_error)
        cv2.putText(image, f"Serial: {serial_status} | Sent: {sent} | ROI: {ROI_MODE}{' (FALLBACK)' if used_fallback else ''}",
                    (15, 102), font, 0.45, (200, 200, 200), 1)

        if show_roi_outline:
            draw_roi_outline(image)

        combo = cv2.addWeighted(image, 0.8, line_image, 1, 1)
        last_combo = combo
        cv2.imshow("Lane Following", combo)

        if SHOW_DEBUG_WINDOWS:
            cv2.imshow("Grayscale", gray)
            cv2.imshow("Gaussian Blur", blur)
            cv2.imshow("Canny Edge", canny)
            cv2.imshow("ROI / Mask", roi)
            if mask_yellow is not None:
                cv2.imshow("Yellow Mask", mask_yellow)

except KeyboardInterrupt:
    print("\nDihentikan (Ctrl+C).")

# =========================================================
# BERSIH-BERSIH
# =========================================================
cap.release()
cv2.destroyAllWindows()

if ser is not None:
    try:
        for _ in range(3):
            ser.write(b"0\n")      # error 0 -> roda kembali lurus
            time.sleep(0.05)
        time.sleep(0.1)
        drain_serial()
        ser.close()
    except (serial.SerialException, OSError):
        pass

print("Selesai.")
