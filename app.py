from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import pickle
import os

app = Flask(__name__)

# ================= LOAD MODEL LSTM =================
MODEL_PATH = "model/prediksi_kata_lstm.h5"
MAP_PATH = "model/char_mapping_lstm.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("prediksi_kata_lstm.h5 tidak ditemukan di folder model/")
if not os.path.exists(MAP_PATH):
    raise FileNotFoundError("char_mapping_lstm.pkl tidak ditemukan di folder model/")

# Load model & mapping
model = tf.keras.models.load_model(MODEL_PATH)

with open(MAP_PATH, "rb") as f:
    char_to_index, index_to_char = pickle.load(f)

SEQ_LENGTH = 5
VOCAB_SIZE = len(char_to_index)

# ================= HOME =================
@app.route('/')
def home():
    return render_template(
        'index.html',
        title='Home',
        content='Silakan pilih tugas di sidebar.'
    )

# ================= PREDIKSI KATA (LSTM) =================
@app.route('/prediksi-kata', methods=['GET', 'POST'])
def prediksi_kata():
    hasil = None

    if request.method == 'POST':
        input_text = request.form['kalimat']

        if len(input_text) >= SEQ_LENGTH:
            last_seq = input_text[-SEQ_LENGTH:]
            try:
                # Konversi karakter ke index
                x = [[char_to_index[c] for c in last_seq]]
                x_one_hot = tf.one_hot(x, VOCAB_SIZE)

                # Prediksi karakter berikutnya
                pred = model.predict(x_one_hot, verbose=0)
                next_char = index_to_char[np.argmax(pred[0])]

                hasil = input_text + next_char
            except KeyError:
                hasil = "Teks mengandung karakter yang tidak dikenal model"
        else:
            hasil = "Minimal masukkan 5 karakter"

    return render_template(
        'index.html',
        title='Prediksi Kata',
        prediction=hasil
    )

# ================= PLACEHOLDER MENU LAIN =================
@app.route('/calculator', methods=['GET', 'POST'])
def calculator():
    result = None

    if request.method == 'POST':
        a = int(request.form['a'])
        b = int(request.form['b'])
        operator = request.form['operator']

        if operator == 'and':
            result = int(bool(a) and bool(b))
        elif operator == 'or':
            result = int(bool(a) or bool(b))
        elif operator == 'gt':
            result = int(a > b)
        elif operator == 'lt':
            result = int(a < b)
        elif operator == 'eq':
            result = int(a == b)

    return render_template(
        'index.html',
        title='Calculator Operator Logika',
        result=result
    )


@app.route('/prediksi-saham')
def prediksi_saham():
    return render_template(
        'index.html',
        title='Prediksi Harga Saham',
        content='Halaman Prediksi Harga Saham'
    )

@app.route('/object-detection')
def object_detection():
    return render_template(
        'index.html',
        title='Pengenalan Object',
        content='Halaman Pengenalan Object'
    )

if __name__ == '__main__':
    app.run(debug=True)
