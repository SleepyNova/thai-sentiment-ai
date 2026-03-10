import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Thai Sentiment AI", # เปลี่ยนชื่อตรงนี้ได้ตามต้องการ
    page_icon="📊" # เปลี่ยนรูปอีโมจิได้ตามต้องการ
)

# 1. โหลดโมเดล AI (WangchanBERTa)
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="poom-sci/WangchanBERTa-finetuned-sentiment")

# ==========================================
# ส่วนที่เพิ่มมาใหม่: แถบด้านข้าง (Sidebar)
# ==========================================
st.sidebar.title("ℹ️ ข้อมูลโปรเจค")
st.sidebar.info("มินิโปรเจค: ระบบวิเคราะห์ความรู้สึกจากข้อความภาษาไทย (Thai Text Sentiment Analysis)")
st.sidebar.markdown("**ผู้จัดทำ:** [นายพงศธร สารเถื่อนแก้ว]")
st.sidebar.markdown("---")
st.sidebar.caption("พัฒนาโดยใช้ Python, Streamlit และ Hugging Face (WangchanBERTa)")

# ==========================================
# 2. ส่วนออกแบบหน้าเว็บหลัก
# ==========================================
st.title("📊 ระบบวิเคราะห์ความรู้สึกจากข้อความภาษาไทย")
st.write("พิมพ์ข้อความรีวิวสินค้า หรือความคิดเห็นลงไป แล้วให้ AI วิเคราะห์ว่าเป็นข้อความแง่บวก แง่ลบ หรือเฉยๆ")

# โหลด AI เตรียมไว้
classifier = load_model()

# กล่องรับข้อความจากผู้ใช้งาน
user_input = st.text_area("ใส่ข้อความของคุณที่นี่ (แนะนำให้ใช้ภาษาไทย):")

# ปุ่มกดเพื่อวิเคราะห์
if st.button("วิเคราะห์ข้อความ"):
    if user_input.strip() == "":
        st.warning("กรุณาพิมพ์ข้อความก่อนกดวิเคราะห์ครับ!")
    else:
        with st.spinner("AI สมองคนไทยกำลังประมวลผล..."):
            # สั่งให้ AI วิเคราะห์
            result = classifier(user_input)
            
            # ดึงผลลัพธ์ออกมา
            label = result[0]['label']
            score = result[0]['score'] * 100 
            
            # แสดงผลลัพธ์บนหน้าเว็บ
            st.markdown("### ผลการวิเคราะห์:")
            if label == 'pos':
                st.success("😊 **ข้อความเชิงบวก (Positive)**")
            elif label == 'neg':
                st.error("😠 **ข้อความเชิงลบ (Negative)**")
            elif label == 'neu':
                st.info("😐 **ข้อความกลางๆ (Neutral)**")
            else:
                st.warning("🤔 **ข้อความประเภทคำถาม/อื่นๆ**")
                
            # ==========================================
            # ส่วนที่เพิ่มมาใหม่: หลอดพลัง (Progress Bar)
            # ==========================================
            st.write(f"**ความมั่นใจของ AI:** {score:.2f}%")
            # สร้างหลอดพลังงาน โดยใส่ค่า 0 ถึง 100 ลงไป
            st.progress(int(score))
                

st.markdown("---") #py -m streamlit run AI_Project.py
