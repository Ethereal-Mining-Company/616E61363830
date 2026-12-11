import streamlit as st, requests
st.title('App')
f1 = st.slider('F1', 0.0, 10.0, 5.0)
f2 = st.slider('F2', 0.0, 10.0, 5.0)
if st.button('Run'):
    res = requests.post('http://127.0.0.1:5000/predict', json={'features': [f1, f2]}).json()
    st.write(res)