# ============================================================
# SIPAKAR-SIBER (sistem.py — FULL)
# Decision Tree + CRUD Rules (DB) + PDF + Excel + Grafik
# ============================================================

import os
import warnings
from datetime import datetime, timedelta
from io import BytesIO

from flask import (
    Flask, render_template, request, redirect, url_for, flash,
    send_file, session
)
from flask_sqlalchemy import SQLAlchemy
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib
from functools import wraps

# PDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# Silence sklearn feature-name warning (optional)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
BASE_DIR = os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "decision_tree.joblib")
CSV_PATH = os.path.join(BASE_DIR, "sample_data.csv")
DB_PATH = os.path.join(BASE_DIR, "cyber_risk.db")

app = Flask(__name__)
app.secret_key = "supersecret-change-this"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + DB_PATH
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

DEFAULT_LOGIN = {
    "username": os.environ.get("APP_LOGIN_USERNAME", "admin").lower(),
    "password": os.environ.get("APP_LOGIN_PASSWORD", "admin123"),
    "display": os.environ.get("APP_LOGIN_DISPLAY", "Admin SIPAKAR")
}

EXPERT_TIPS = {
    "Tinggi": [
        {
            "title": "NIST CSF - Respond/Recover",
            "detail": "Aktifkan playbook insiden, lakukan isolasi sistem terdampak, dan siapkan komunikasi pemulihan resmi."
        },
        {
            "title": "ISO/IEC 27005",
            "detail": "Prioritaskan pengendalian terhadap aset bernilai tinggi dan lakukan evaluasi risiko ulang setelah mitigasi."
        }
    ],
    "Sedang": [
        {
            "title": "NIST CSF - Protect",
            "detail": "Perkuat kontrol akses dan lakukan hardening konfigurasi untuk mencegah eskalasi risiko."
        },
        {
            "title": "ISO/IEC 27001 Annex A",
            "detail": "Terapkan patch rutin dan monitoring log untuk mendeteksi aktivitas mencurigakan sejak dini."
        }
    ],
    "Rendah": [
        {
            "title": "ISO/IEC 27005 Monitoring",
            "detail": "Lanjutkan monitoring berkala dan edukasi pengguna agar eksposur tetap minimal."
        },
        {
            "title": "NIST CSF - Identify",
            "detail": "Evaluasi ulang inventaris aset dan update baseline keamanan setiap perubahan infrastruktur."
        }
    ],
    "default": [
        {
            "title": "Cybersecurity Frameworks",
            "detail": "Gunakan kombinasi NIST CSF dan ISO/IEC 27005 untuk memastikan mitigasi berbasis standar internasional."
        }
    ]
}

GLOBAL_ALERTS = [
    {
        "title": "Zero-day Exploitation",
        "source": "MITRE ATT&CK TA0001",
        "action": "Aktifkan virtual patching sementara dan percepat proses update vendor."
    },
    {
        "title": "Business Email Compromise (BEC)",
        "source": "FBI IC3 / NIST CSF PR.AT",
        "action": "Terapkan verifikasi multi-faktor dan pelatihan anti-phishing bagi pengguna prioritas."
    },
    {
        "title": "Ransomware-as-a-Service",
        "source": "ENISA Threat Landscape",
        "action": "Pastikan backup terenkripsi dan lakukan uji restore berkala."
    }
]

PRE_ANALYSIS_TIPS = [
    {
        "title": "Identifikasi Aset Kritikal",
        "detail": "NIST CSF (Identify): pastikan aset yang dianalisis sudah dipetakan beserta pemilik dan tingkat kepentingannya."
    },
    {
        "title": "Validasi Data Ancaman",
        "detail": "ISO/IEC 27005: gunakan sumber intelijen tepercaya (CERT, ENISA) sebelum memilih ancaman dan kerentanan."
    },
    {
        "title": "Koordinasi Mitigasi",
        "detail": "NIST CSF (Protect/Respond): siapkan kontak tim insiden untuk memastikan rekomendasi dapat langsung dieksekusi."
    }
]

# ------------------------------------------------------------
# CONTEXT PROCESSOR (untuk base.html footer tahun)
# ------------------------------------------------------------
@app.context_processor
def inject_year():
    return {"current_year": datetime.now().year}


# ------------------------------------------------------------
# AUTH HELPERS
# ------------------------------------------------------------
def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not session.get("user"):
            flash("Silakan login terlebih dahulu.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped_view


def sanitize_next(next_url):
    if next_url and next_url.startswith("/"):
        return next_url
    return None


def get_expert_tips(level):
    return EXPERT_TIPS.get(level, EXPERT_TIPS["default"])


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user"):
        return redirect(url_for("home"))

    next_page = sanitize_next(request.args.get("next") or request.form.get("next"))

    error = None

    if request.method == "POST":
        raw_username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if raw_username and password:
            if raw_username.lower() == DEFAULT_LOGIN["username"] and password == DEFAULT_LOGIN["password"]:
                session["user"] = {
                    "username": raw_username.lower(),
                    "display": DEFAULT_LOGIN["display"]
                }
                flash("Login berhasil. Selamat datang!", "success")
                return redirect(next_page or url_for("home"))

        error = "Username atau password tidak sesuai."

    return render_template("login.html", error=error, next_page=next_page)


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Anda telah logout.", "info")
    return redirect(url_for("login"))


# ------------------------------------------------------------
# DATABASE MODELS
# ------------------------------------------------------------
class Analysis(db.Model):
    __tablename__ = "riwayat_analisis"

    id = db.Column(db.Integer, primary_key=True)
    ancaman = db.Column(db.String(200))
    kerentanan = db.Column(db.String(200))
    dampak = db.Column(db.String(50))
    frekuensi = db.Column(db.Integer)
    model_pred = db.Column(db.String(50))
    final_risk = db.Column(db.String(50))
    rekomendasi = db.Column(db.Text)
    waktu = db.Column(db.DateTime, default=datetime.utcnow)


class Rule(db.Model):
    __tablename__ = "rules"

    id = db.Column(db.Integer, primary_key=True)
    ancaman = db.Column(db.String(200), default="ANY")       # malware / phishing / ANY
    kerentanan = db.Column(db.String(200), default="ANY")    # firewall_off / ANY
    dampak = db.Column(db.String(50), default="ANY")         # low/medium/high/ANY
    min_frekuensi = db.Column(db.Integer, default=0)
    risiko = db.Column(db.String(50), default="Rendah")      # Tinggi / Sedang / Rendah
    rekomendasi = db.Column(db.Text, default="")


# ------------------------------------------------------------
# MAKE SAMPLE CSV (if missing)
# ------------------------------------------------------------
def create_sample_data():
    data = pd.DataFrame([
        ["phishing","users_untrained","medium",10,"Sedang"],
        ["phishing","filter_email_weak","low",3,"Rendah"],
        ["malware","firewall_off","high",40,"Tinggi"],
        ["malware","patch_outdated","medium",15,"Sedang"],
        ["sql_injection","input_validation_weak","high",35,"Tinggi"],
        ["sql_injection","port_open","medium",20,"Sedang"],
        ["ddos","firewall_on","high",50,"Tinggi"],
        ["ransomware","unpatched_highpriv","high",60,"Tinggi"],
        ["phishing","encryption_weak","low",2,"Rendah"]
    ], columns=["ancaman","kerentanan","dampak","frekuensi","risk"])
    data.to_csv(CSV_PATH, index=False)
    print("Sample dataset created at", CSV_PATH)


# ------------------------------------------------------------
# TRAIN / LOAD MODEL (joblib meta includes factor levels)
# ------------------------------------------------------------
def train_model():
    df = pd.read_csv(CSV_PATH)

    anc_code, anc_levels = pd.factorize(df["ancaman"])
    ker_code, ker_levels = pd.factorize(df["kerentanan"])
    dam_code, dam_levels = pd.factorize(df["dampak"])

    X = pd.DataFrame({
        "ancaman": anc_code,
        "kerentanan": ker_code,
        "dampak": dam_code,
        "frekuensi": df["frekuensi"]
    })
    y = df["risk"]

    model = DecisionTreeClassifier(max_depth=6, random_state=42)
    model.fit(X, y)

    meta = {
        "ancaman_levels": list(anc_levels),
        "kerentanan_levels": list(ker_levels),
        "dampak_levels": list(dam_levels)
    }
    joblib.dump((model, meta), MODEL_PATH)
    print("Model trained and saved to", MODEL_PATH)
    return model, meta


def load_model():
    if not os.path.exists(CSV_PATH):
        create_sample_data()

    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return train_model()
    else:
        return train_model()


model, meta = load_model()


# ------------------------------------------------------------
# ENCODE input untuk model predict
# ------------------------------------------------------------
def encode_input(a, k, d, f):
    def encode(val, arr):
        try:
            return arr.index(val)
        except ValueError:
            # map unseen categories to new index (len)
            return len(arr)

    return [[
        encode(a, meta["ancaman_levels"]),
        encode(k, meta["kerentanan_levels"]),
        encode(d, meta["dampak_levels"]),
        int(f)
    ]]


# ------------------------------------------------------------
# RULE-BASED REASONING (dari DB Rules)
# ------------------------------------------------------------
def get_rekom(a, k, d, f):
    # rules prioritized by id ascending
    rules = Rule.query.order_by(Rule.id).all()
    for r in rules:
        anc_ok = (r.ancaman == "ANY") or (r.ancaman == a)
        ker_ok = (r.kerentanan == "ANY") or (r.kerentanan == k)
        dam_ok = (r.dampak == "ANY") or (r.dampak == d)
        frek_ok = (f >= (r.min_frekuensi or 0))
        if anc_ok and ker_ok and dam_ok and frek_ok:
            return r.risiko, (r.rekomendasi or "")
    return "Rendah", "Monitoring rutin."


# ------------------------------------------------------------
# ROUTES: BASIC PAGES
# ------------------------------------------------------------
@app.route("/")
@login_required
def home():
    total = Analysis.query.count()
    week_total = Analysis.query.filter(Analysis.waktu >= datetime.utcnow() - timedelta(days=7)).count()
    high = Analysis.query.filter_by(final_risk="Tinggi").count()
    mitigate = Analysis.query.filter(Analysis.final_risk != "Tinggi").count()
    percent = round((mitigate / total) * 100, 1) if total else 0
    return render_template(
        "index.html",
        total_entries=total,
        week_entries=week_total,
        high_entries=high,
        mitigate_percent=percent,
        global_alerts=GLOBAL_ALERTS
    )


@app.route("/analisis")
@login_required
def analisis():
    return render_template(
        "analisis.html",
        ancaman_opts=meta.get("ancaman_levels", []),
        kerentanan_opts=meta.get("kerentanan_levels", []),
        dampak_opts=meta.get("dampak_levels", []),
        pre_tips=PRE_ANALYSIS_TIPS
    )


# process form -> save Analysis -> show hasil with entry_id
@app.route("/proses", methods=["POST"])
@login_required
def proses():
    anc = request.form.get("ancaman")
    ker = request.form.get("kerentanan")
    dam = request.form.get("dampak")
    try:
        frek = int(request.form.get("frekuensi", 0))
    except ValueError:
        frek = 0

    encoded = encode_input(anc, ker, dam, frek)
    try:
        pred = model.predict(encoded)[0]
    except Exception:
        pred = "Rendah"

    rule_risk, rekom = get_rekom(anc, ker, dam, frek)

    final_risk = rule_risk if rule_risk == "Tinggi" else pred

    entry = Analysis(
        ancaman=anc,
        kerentanan=ker,
        dampak=dam,
        frekuensi=frek,
        model_pred=pred,
        final_risk=final_risk,
        rekomendasi=rekom
    )
    db.session.add(entry)
    db.session.commit()

    return render_template(
        "hasil.html",
        ancaman=anc,
        kerentanan=ker,
        dampak=dam,
        frekuensi=frek,
        model_pred=pred,
        final_risk=final_risk,
        rekom=rekom,
        entry_id=entry.id,
        expert_tips=get_expert_tips(final_risk)
    )


# history + send data for charts
@app.route("/history")
@login_required
def history():
    rows = Analysis.query.order_by(Analysis.waktu.desc()).all()
    high = Analysis.query.filter_by(final_risk="Tinggi").count()
    med = Analysis.query.filter_by(final_risk="Sedang").count()
    low = Analysis.query.filter_by(final_risk="Rendah").count()

    # ancaman counts
    ancaman_count = {}
    for r in rows:
        ancaman_count[r.ancaman] = ancaman_count.get(r.ancaman, 0) + 1

    ancaman_labels = list(ancaman_count.keys())
    ancaman_counts = list(ancaman_count.values())

    return render_template(
        "history.html",
        rows=rows,
        high=high,
        med=med,
        low=low,
        ancaman_labels=ancaman_labels,
        ancaman_counts=ancaman_counts
    )


@app.route("/history/delete/<int:id>", methods=["POST"])
@login_required
def delete_history(id):
    entry = Analysis.query.get_or_404(id)
    db.session.delete(entry)
    db.session.commit()
    flash(f"Riwayat analisis #{id} telah dihapus.", "success")
    return redirect(url_for("history"))


@app.route("/history/delete_week", methods=["POST"])
@login_required
def delete_history_week():
    cutoff = datetime.utcnow() - timedelta(days=7)
    deleted = Analysis.query.filter(Analysis.waktu >= cutoff).delete()
    db.session.commit()
    if deleted:
        flash(f"{deleted} riwayat dalam 7 hari terakhir dihapus.", "success")
    else:
        flash("Tidak ada riwayat dalam 7 hari terakhir.", "info")
    return redirect(url_for("history"))


@app.route("/history/delete_by_risk", methods=["POST"])
@login_required
def delete_history_by_risk():
    risk = request.form.get("risk_level")
    allowed = {"Tinggi", "Sedang", "Rendah"}
    if risk not in allowed:
        flash("Level risiko tidak valid.", "warning")
        return redirect(url_for("history"))

    deleted = Analysis.query.filter_by(final_risk=risk).delete()
    db.session.commit()
    flash(f"{deleted} riwayat dengan risiko {risk} dihapus.", "success")
    return redirect(url_for("history"))


# ------------------------------------------------------------
# ADMIN RULES CRUD
# ------------------------------------------------------------
@app.route("/admin/rules")
@login_required
def admin_rules():
    rules = Rule.query.order_by(Rule.id).all()
    return render_template("admin_rules.html", rules=rules)


@app.route("/admin/rules/add", methods=["GET", "POST"])
@login_required
def admin_add_rule():
    if request.method == "POST":
        ancaman = request.form.get("ancaman", "ANY") or "ANY"
        kerentanan = request.form.get("kerentanan", "ANY") or "ANY"
        dampak = request.form.get("dampak", "ANY") or "ANY"
        min_frekuensi = int(request.form.get("min_frekuensi") or 0)
        risiko = request.form.get("risiko", "Rendah") or "Rendah"
        rekomendasi = request.form.get("rekomendasi", "") or ""

        r = Rule(
            ancaman=ancaman,
            kerentanan=kerentanan,
            dampak=dampak,
            min_frekuensi=min_frekuensi,
            risiko=risiko,
            rekomendasi=rekomendasi
        )
        db.session.add(r)
        db.session.commit()
        flash("Rule berhasil ditambahkan.", "success")
        return redirect(url_for("admin_rules"))

    return render_template("admin_add_rule.html")


@app.route("/admin/rules/edit/<int:id>", methods=["GET", "POST"])
@login_required
def admin_edit_rule(id):
    r = Rule.query.get_or_404(id)
    if request.method == "POST":
        r.ancaman = request.form.get("ancaman", r.ancaman)
        r.kerentanan = request.form.get("kerentanan", r.kerentanan)
        r.dampak = request.form.get("dampak", r.dampak)
        r.min_frekuensi = int(request.form.get("min_frekuensi") or r.min_frekuensi or 0)
        r.risiko = request.form.get("risiko", r.risiko)
        r.rekomendasi = request.form.get("rekomendasi", r.rekomendasi)
        db.session.commit()
        flash("Rule berhasil diupdate.", "success")
        return redirect(url_for("admin_rules"))

    return render_template("admin_edit_rule.html", rule=r)


@app.route("/admin/rules/delete/<int:id>", methods=["POST", "GET"])
@login_required
def admin_delete_rule(id):
    r = Rule.query.get_or_404(id)
    db.session.delete(r)
    db.session.commit()
    flash("Rule berhasil dihapus.", "warning")
    return redirect(url_for("admin_rules"))


# ------------------------------------------------------------
# EXPORT hasil ANALISIS -> PDF (ReportLab)
# ------------------------------------------------------------
@app.route("/hasil/<int:id>/pdf")
@login_required
def hasil_pdf(id):
    entry = Analysis.query.get_or_404(id)

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    x_margin = 40
    y = height - 50

    c.setFont("Helvetica-Bold", 14)
    c.drawString(x_margin, y, "Laporan Hasil Analisis Risiko Siber")
    y -= 26

    c.setFont("Helvetica", 10)
    info_lines = [
        f"ID Analisis : {entry.id}",
        f"Waktu       : {entry.waktu.strftime('%d-%m-%Y %H:%M:%S')}",
        f"Ancaman     : {entry.ancaman}",
        f"Kerentanan  : {entry.kerentanan}",
        f"Dampak      : {entry.dampak}",
        f"Frekuensi   : {entry.frekuensi}",
        f"Prediksi MDL: {entry.model_pred}",
        f"Final Risk  : {entry.final_risk}",
        "",
        "Rekomendasi:"
    ]

    for line in info_lines:
        c.drawString(x_margin, y, line)
        y -= 14
        if y < 60:
            c.showPage()
            y = height - 40

    # wrap rekomendasi
    import textwrap
    wrapped = textwrap.wrap(entry.rekomendasi or "", 90)
    for w in wrapped:
        c.drawString(x_margin + 6, y, "- " + w)
        y -= 12
        if y < 60:
            c.showPage()
            y = height - 40

    c.setFont("Helvetica-Oblique", 8)
    c.drawString(x_margin, 30, "Generated by Sistem Pakar Analisis Risiko Siber")
    c.showPage()
    c.save()
    buffer.seek(0)

    filename = f"laporan_analisis_{entry.id}.pdf"
    return send_file(buffer, as_attachment=True, download_name=filename, mimetype="application/pdf")


# ------------------------------------------------------------
# EXPORT HISTORY -> EXCEL (.xlsx)
# ------------------------------------------------------------
@app.route("/history/export_excel")
@login_required
def export_history_excel():
    rows = Analysis.query.order_by(Analysis.waktu.desc()).all()
    data = []
    for r in rows:
        data.append({
            "ID": r.id,
            "Ancaman": r.ancaman,
            "Kerentanan": r.kerentanan,
            "Dampak": r.dampak,
            "Frekuensi": r.frekuensi,
            "Prediksi Model": r.model_pred,
            "Final Risk": r.final_risk,
            "Rekomendasi": r.rekomendasi,
            "Waktu": r.waktu.strftime("%d-%m-%Y %H:%M:%S")
        })
    df = pd.DataFrame(data)
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Riwayat")
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="riwayat_analisis.xlsx", mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ------------------------------------------------------------
# DEBUG: small endpoint to inspect templates & DB counts
# ------------------------------------------------------------
@app.route("/_debug_templates")
@login_required
def _debug_templates():
    tdir = os.path.join(BASE_DIR, "templates")
    files = []
    try:
        files = sorted(os.listdir(tdir))
    except Exception as e:
        files = ["ERROR: " + str(e)]
    try:
        rules_count = Rule.query.count()
        analysis_count = Analysis.query.count()
    except Exception as e:
        rules_count = "DB_ERROR: " + str(e)
        analysis_count = "DB_ERROR: " + str(e)
    return {
        "templates_folder": tdir,
        "templates_files": files,
        "rules_count": rules_count,
        "analysis_count": analysis_count
    }


# ------------------------------------------------------------
# INIT DB + RUN
# ------------------------------------------------------------
with app.app_context():
    db.create_all()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
