import streamlit as st
import joblib
import numpy as np
# import google.generativeai as genai
from google import genai
from google.genai import types

st.set_page_config(
    page_title = "Siklus Menstruasi",
    page_icon = "🌸",
    layout="wide"
)

@st.cache_resource
def load_ml_model():
    return joblib.load("models/rf_cycle_model.pkl")

model = load_ml_model()

# GENAI_API_KEY = st.secrets.get("GEMINI_API_KEY")
# if GENAI_API_KEY:
#     genai.configure(api_key=GENAI_API_KEY)

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

System_instruct = """
Anda adalah asisten edukasi
"""
st.title("🌸Siklus Menstruasi🌸")
st.caption("Prediksi siklus")

tab1, tab2 = st.tabs(["🔮 Prediksi Siklus", "💬 Edukasi & Chatbot"])

with tab1:
    st.subheader("Input Data Siklus Menstruasi")

    col1,col2 = st.columns(2)
    with col1:
        age = st.number_input("Usia Anda(dalam Tahun)", 10, 50,22)
        cycle_number = st.number_input("Berapa lama siklus saat ini(dalam angka)",1,100,1)
    with col2:
        prev_length = st.number_input("Durasi siklus saat ini(dalam Hari)", 15,60,28)

    if st.button("Hitung estimasi siklus berikutnya", type="primary"):
        input_data = np.array([[age,cycle_number, prev_length]])
        prediction = model.predict(input_data)[0]

        st.success(f"🗓️ Estimasi durasi siklus berikutnya: **{int(round(prediction))} Hari**")
        st.info("Catatan: Prediksi dihitung berdasarkan histori pola siklus yang dimasukkan dan kelompok usia")

with tab2:
    st.subheader("Tanya Asisten kesehatan")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Tanyakan padaku yang kamu khawatirkan"):
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # with st.chat_message("assistant"):
        #     if not GENAI_API_KEY:
        #         st.error("API Key Gemini belum dikonfigurasi")
        #     else:
        #         try:
        #             gemini_model = genai.GenerativeModel(
        #                 model_name="gemini-pro",
        #                 system_instruction=System_instruct
        #             )
        #             response = gemini_model.generate_content(prompt)
        #             st.markdown(response.text)
        #             st.session_state.messages.append({"role":"assistant", "content":response.text})
        #         except Exception as e:
        #             st.error(f"Kesalahan data:{e}")

        with st.chat_message("assistant"):
                api_key = st.secrets.get("GEMINI_API_KEY")
                if not api_key:
                    st.error("API Key Gemini belum dikonfigurasi")
                else:
                    try:
                        client = genai.Client(api_key=api_key)
                        response = client.models.generate_content(
                            model = "gemini-3.6-flash",
                            contents=prompt,
                            config={
                                "system_instruction":System_instruct
                            }
                        )
                        st.markdown(response.text)
                        st.session_state.messages.append({"role":"assistant","content":response.text})
                    except Exception as e:
                        st.error(f"Kesalahan data:{e}")