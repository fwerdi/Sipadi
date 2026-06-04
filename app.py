"""
app.py
Flask backend untuk prediksi hasil panen padi Ciherang
Jalankan: python app.py
Server: http://localhost:5000
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

# ============================================================
# Inisialisasi Flask
# ============================================================
app = Flask(__name__)
CORS(app)  # izinkan frontend akses backend (cross-origin)

# ============================================================
# Load model saat server pertama dijalankan
# ============================================================
print("📂 Loading model...")
with open('model_panen.pkl', 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
FITUR = model_data['fitur']
print(f"✅ Model siap: {model_data['versi']}")

# ============================================================
# Mapping kategori teks → angka (sesuai dataset)
# ============================================================
MAP_IRIGASI = {
    'teknis': 3,
    'setengah': 2,
    'sederhana': 1,
    'tadah': 0
}
MAP_TANAH = {
    'lempung': 3,
    'liat': 2,
    'gambut': 1,
    'pasir': 0
}
MAP_MUSIM = {
    'MH': 1,  # musim hujan
    'MK': 0   # musim kemarau
}
MAP_HAMA = {
    'tidak ada': 0,
    'ringan': 1,
    'sedang': 2,
    'berat': 3
}

# ============================================================
# Endpoint: GET / — cek server hidup
# ============================================================
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'ok',
        'pesan': 'Server prediksi panen aktif',
        'endpoint': 'POST /prediksi'
    })

# ============================================================
# Endpoint: POST /prediksi — prediksi hasil panen
# ============================================================
@app.route('/prediksi', methods=['POST'])
def prediksi():
    try:
        data = request.get_json()

        # Validasi: pastikan semua field ada
        field_wajib = [
            'curah_hujan', 'suhu', 'pupuk_N', 'pupuk_P', 'pupuk_K',
            'irigasi', 'jenis_tanah', 'musim', 'hama', 'penyakit'
        ]
        for field in field_wajib:
            if field not in data:
                return jsonify({'error': f'Field "{field}" tidak ditemukan'}), 400

        # Konversi kategori teks → angka
        irigasi_num  = MAP_IRIGASI.get(data['irigasi'], 2)
        tanah_num    = MAP_TANAH.get(data['jenis_tanah'], 3)
        musim_num    = MAP_MUSIM.get(data['musim'], 1)
        hama_num     = MAP_HAMA.get(data['hama'], 0)
        penyakit_num = MAP_HAMA.get(data['penyakit'], 0)  # skala sama

        # Susun input sesuai urutan FITUR model
        input_array = np.array([[
            float(data['curah_hujan']),   # curah_hujan_mm
            float(data['suhu']),           # suhu_celsius
            float(data['pupuk_N']),        # pupuk_N_kgha
            float(data['pupuk_P']),        # pupuk_P_kgha
            float(data['pupuk_K']),        # pupuk_K_kgha
            irigasi_num,                   # irigasi (0-3)
            tanah_num,                     # jenis_tanah (0-3)
            musim_num,                     # musim (0/1)
            hama_num,                      # hama (0-3)
            penyakit_num                   # penyakit (0-3)
        ]])

        # Prediksi
        hasil = float(model.predict(input_array)[0])
        hasil = round(max(1.5, min(9.5, hasil)), 2)

        # Hitung total produksi
        luas = float(data.get('luas_lahan', 1.0))
        total_produksi = round(hasil * luas, 2)

        # Tentukan status
        if hasil >= 5.5:
            status = 'bagus'
            keterangan = 'Di atas rata-rata Ciherang (5-7 ton/ha)'
        elif hasil >= 4.0:
            status = 'sedang'
            keterangan = 'Masih bisa dioptimalkan'
        else:
            status = 'kurang'
            keterangan = 'Perlu perhatian lebih pada budidaya'

        # Saran otomatis
        saran = []
        if hama_num >= 2:
            saran.append('Tangani hama segera, dampaknya besar ke hasil panen.')
        if float(data['pupuk_N']) < 150:
            saran.append('Dosis Urea masih rendah, rekomendasi 200 kg/ha untuk Ciherang.')
        if float(data['curah_hujan']) < 150 and irigasi_num < 2:
            saran.append('Curah hujan rendah, pastikan irigasi cukup.')
        if not saran:
            saran.append('Kondisi budidaya sudah cukup optimal.')

        return jsonify({
            'prediksi_tonh':    hasil,
            'satuan':           'ton/ha',
            'total_produksi':   total_produksi,
            'satuan_total':     'ton',
            'status':           status,
            'keterangan':       keterangan,
            'saran':            saran[0],
            'rata_rata_daerah': 5.8
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================
# Jalankan server
# ============================================================
if __name__ == '__main__':
    print("🚀 Server Flask berjalan di http://localhost:5000")
    app.run(debug=True, port=5000)
