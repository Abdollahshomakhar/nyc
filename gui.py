import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ===================================================
# تنظیمات صفحه
# ===================================================
st.set_page_config(
    page_title="سیستم پیش‌بینی جرایم",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================================================
# لود مدل
# ===================================================
@st.cache_resource
def load_model():
    model = joblib.load('crime_xgboost_model.pkl')
    features = joblib.load('my_features.pkl')
    return model, features

model, features = load_model()

# ===================================================
# عنوان اصلی
# ===================================================
st.title("🚔 سیستم پیش‌بینی نوع جرم")
st.markdown("---")

# ===================================================
# سایدبار برای ورودی
# ===================================================
with st.sidebar:
    st.header("📋 اطلاعات ورودی")
    st.markdown("---")
    
    # اطلاعات مکانی
    st.subheader("📍 اطلاعات مکانی")
    col1, col2 = st.columns(2)
    with col1:
        latitude = st.number_input("عرض جغرافیایی", value=40.7128, format="%.6f")
    with col2:
        longitude = st.number_input("طول جغرافیایی", value=-74.0060, format="%.6f")
    
    x_coord = st.number_input("مختصات X", value=1000000)
    y_coord = st.number_input("مختصات Y", value=200000)
    
    # اطلاعات دموگرافیک
    st.markdown("---")
    st.subheader("👤 اطلاعات دموگرافیک")
    
    age_options = {1: "کمتر از 18 سال", 2: "18-24 سال", 3: "25-44 سال", 4: "45-64 سال", 5: "65+ سال"}
    age_ordinal = st.selectbox("گروه سنی", options=list(age_options.keys()), format_func=lambda x: age_options[x])
    
    sex = st.radio("جنسیت", options=["مرد", "زن"])
    perp_sex_m = 1 if sex == "مرد" else 0
    
    # نژاد
    st.markdown("---")
    st.subheader("🌍 نژاد")
    race_freq = st.slider("فراوانی نژاد در جرایم", 0.0, 1.0, 0.1, help="احتمال ارتکاب جرم توسط این نژاد")
    
    # منطقه
    st.markdown("---")
    st.subheader("🏢 منطقه")
    boro_options = {
        "K": "بروکلین",
        "M": "منهتن", 
        "Q": "کویینز",
        "S": "استیتن آیلند"
    }
    boro = st.selectbox("منطقه", options=list(boro_options.keys()), format_func=lambda x: boro_options[x])
    
    # ایجاد دیکشنری برای One-Hot
    boro_cols = {
        'ARREST_BORO_K': 1 if boro == 'K' else 0,
        'ARREST_BORO_M': 1 if boro == 'M' else 0,
        'ARREST_BORO_Q': 1 if boro == 'Q' else 0,
        'ARREST_BORO_S': 1 if boro == 'S' else 0
    }


# ===================================================
# ستون‌های اصلی
# ===================================================
# ===================================================
# ستون‌های اصلی
# ===================================================
col1, col2, col3 = st.columns(3)

# ترتیب درست ستون‌ها (مطابق با مدل)
features = [
    'X_COORD_CD', 'Y_COORD_CD', 'Latitude', 'Longitude',
    'PERP_SEX_M', 'ARREST_BORO_K', 'ARREST_BORO_M', 'ARREST_BORO_Q',
    'ARREST_BORO_S', 'AGE_ORDINAL', 'PERP_RACE_FREQ'
]

# آماده‌سازی داده برای پیش‌بینی
input_data = pd.DataFrame([{
    'X_COORD_CD': x_coord,
    'Y_COORD_CD': y_coord,
    'Latitude': latitude,
    'Longitude': longitude,
    'PERP_SEX_M': perp_sex_m,
    'ARREST_BORO_K': 1 if boro == 'K' else 0,
    'ARREST_BORO_M': 1 if boro == 'M' else 0,
    'ARREST_BORO_Q': 1 if boro == 'Q' else 0,
    'ARREST_BORO_S': 1 if boro == 'S' else 0,
    'AGE_ORDINAL': age_ordinal,
    'PERP_RACE_FREQ': race_freq
}])

# اطمینان از ترتیب صحیح ستون‌ها
input_data = input_data[features]

# نمایش داده ورودی برای دیباگ (اختیاری - می‌تونی حذف کنی)
st.sidebar.write("داده ورودی:", input_data.iloc[0].to_dict())

# پیش‌بینی
prediction = model.predict(input_data)[0]
pred_proba = model.predict_proba(input_data)[0]

# نقشه کلاس‌ها
class_map = {0: "تخلف (Violation)", 1: "جنحه (Misdemeanor)", 2: "جنایت (Felony)"}
colors = {0: "#00FF00", 1: "#FFA500", 2: "#FF0000"}

# ===================================================
# کارت‌های نمایش نتایج
# ===================================================
with col1:
    st.metric("نوع جرم پیش‌بینی شده", class_map[prediction])
    
with col2:
    confidence = pred_proba[prediction] * 100
    st.metric("میزان اطمینان", f"{confidence:.1f}%")
    
with col3:
    risk_level = "پرریسک 🔴" if prediction == 2 else "متوسط 🟡" if prediction == 1 else "کم ریسک 🟢"
    st.metric("وضعیت ریسک", risk_level)

# ===================================================
# نمودار احتمال کلاس‌ها
# ===================================================
st.markdown("---")
st.subheader("📊 توزیع احتمالات")

fig_proba = go.Figure(data=[
    go.Bar(
        x=[class_map[0], class_map[1], class_map[2]],
        y=pred_proba * 100,
        marker_color=[colors[0], colors[1], colors[2]],
        text=[f"{p*100:.1f}%" for p in pred_proba],
        textposition='auto',
    )
])

fig_proba.update_layout(
    title="احتمال وقوع هر نوع جرم",
    xaxis_title="نوع جرم",
    yaxis_title="درصد احتمال (%)",
    height=400,
    showlegend=False
)

st.plotly_chart(fig_proba, use_container_width=True)

# ===================================================
# نمایش اطلاعات مکانی با کارت
# ===================================================
st.markdown("---")
st.subheader("🗺️ اطلاعات موقعیت جغرافیایی")

col_map1, col_map2, col_map3 = st.columns(3)

with col_map1:
    st.info(f"📍 **عرض جغرافیایی:** {latitude:.6f}")
    st.info(f"📍 **طول جغرافیایی:** {longitude:.6f}")

with col_map2:
    st.info(f"📐 **مختصات X:** {x_coord}")
    st.info(f"📐 **مختصات Y:** {y_coord}")

with col_map3:
    st.info(f"🏢 **منطقه:** {boro_options[boro]}")
    st.info(f"👤 **جنسیت:** {sex}")

# ===================================================
# نمودار رادار برای عوامل خطر
# ===================================================
st.markdown("---")
st.subheader("🎯 تحلیل عوامل خطر")

# محاسبه امتیاز خطر برای هر عامل
risk_factors = {
    'موقعیت مکانی': abs(latitude - 40.7128) + abs(longitude + 74.0060),
    'منطقه پرخطر': 1 if boro in ['K', 'M'] else 0.5,
    'سن': 1 if age_ordinal in [2, 3] else 0.5,
    'جنسیت': 0.7 if perp_sex_m == 1 else 0.3,
    'نژاد': race_freq
}

fig_radar = go.Figure(data=go.Scatterpolar(
    r=list(risk_factors.values()),
    theta=list(risk_factors.keys()),
    fill='toself',
    marker=dict(color='red', size=8),
    line=dict(color='red', width=2)
))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 2]
        )),
    title="امتیاز عوامل خطر (عدد بزرگتر = خطر بیشتر)",
    height=400,
    showlegend=False
)

st.plotly_chart(fig_radar, use_container_width=True)

# ===================================================
# تحلیل اهمیت ویژگی‌ها
# ===================================================
st.markdown("---")
st.subheader("🔍 عوامل مؤثر در پیش‌بینی")

try:
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    fig_importance = go.Figure(data=[
        go.Bar(
            x=feature_importance['importance'],
            y=feature_importance['feature'],
            orientation='h',
            marker_color='lightblue',
            text=feature_importance['importance'].round(3),
            textposition='outside'
        )
    ])
    
    fig_importance.update_layout(
        title="اهمیت هر ویژگی در تصمیم‌گیری مدل",
        xaxis_title="اهمیت",
        yaxis_title="ویژگی",
        height=500
    )
    
    st.plotly_chart(fig_importance, use_container_width=True)
except:
    st.info("اطلاعات اهمیت ویژگی‌ها در دسترس نیست")

# ===================================================
# توصیه‌های امنیتی
# ===================================================
st.markdown("---")
st.subheader("⚠️ توصیه‌های امنیتی")

if prediction == 2:
    st.error("""
    🚨 **هشدار شدید!** 
    - احتمال وقوع جنایت (Felony) بالا است
    - نیاز به حضور فوری پلیس پیشنهاد می‌شود
    - گشت‌زنی تقویت شده در منطقه
    """)
elif prediction == 1:
    st.warning("""
    ⚠️ **هشدار متوسط!** 
    - احتمال وقوع جنحه (Misdemeanor) وجود دارد
    - گشت‌زنی منظم توصیه می‌شود
    - نظارت بیشتر در ساعات شلوغ
    """)
else:
    st.success("""
    ✅ **وضعیت عادی!** 
    - ریسک پایین است
    - نظارت معمولی کافی است
    - وضعیت امنیتی مطلوب
    """)

# ===================================================
# نمودار گیج (Gauge) برای نمایش ریسک
# ===================================================
st.markdown("---")
st.subheader("📈 سطح ریسک کلی")

risk_score = pred_proba[2] * 100  # درصد احتمال Felony

fig_gauge = go.Figure(go.Indicator(
    mode = "gauge+number+delta",
    value = risk_score,
    title = {'text': "شاخص ریسک (%)"},
    domain = {'x': [0, 1], 'y': [0, 1]},
    gauge = {
        'axis': {'range': [None, 100], 'tickwidth': 1},
        'bar': {'color': "darkred"},
        'steps': [
            {'range': [0, 30], 'color': "lightgreen"},
            {'range': [30, 70], 'color': "orange"},
            {'range': [70, 100], 'color': "red"}
        ],
        'threshold': {
            'line': {'color': "black", 'width': 4},
            'thickness': 0.75,
            'value': risk_score
        }
    }
))

fig_gauge.update_layout(height=300)
st.plotly_chart(fig_gauge, use_container_width=True)

# ===================================================
# فوتر
# ===================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>سیستم پیش‌بینی جرایم | نسخه 1.0 | داده‌های NYPD</div>",
    unsafe_allow_html=True
)