from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)
model = load_model("brain_tumor_model.h5")  # تأكدي من الاسم

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    if request.method == "POST":
        file = request.files["image"]
        if file:
            path = os.path.join("static", file.filename)
            file.save(path)

            img = load_img(path, target_size=(150,150))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = model.predict(img_array)[0][0]
            prediction = "Tumor Detected 🧠" if pred > 0.5 else "No Tumor 👍"

            return render_template("index.html", prediction=prediction, img_path=path)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)

//---------------------//



import streamlit as st
import numpy as np
import cv2
from keras.models import load_model
from PIL import Image

# تحميل النموذج
model = load_model("model.h5")  # تأكدي من اسم الملف

# عنوان التطبيق
st.title("🔍 Brain Tumor Classification")
st.write("ارفع صورة أشعة رنين مغناطيسي (MRI) وسيتم التنبؤ بوجود ورم أو لا")

# تحميل الصورة
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # عرض الصورة
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded MRI Image", use_column_width=True)

    # زر التنبؤ
    if st.button("🔮 Predict"):
        # تجهيز الصورة
        img = np.array(image)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        # التنبؤ
        prediction = model.predict(img)[0][0]
        result = "🧠 Tumor Detected" if prediction > 0.5 else "✅ No Tumor Detected"

        # عرض النتيجة
        st.success(f"Result: {result}")
