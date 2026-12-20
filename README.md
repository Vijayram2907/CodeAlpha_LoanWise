import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LoanWise", page_icon="🏦", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700;800&display=swap');
html, body, p, label, .stMarkdown { font-family: 'Montserrat', sans-serif; }
.stApp { background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 55%, #FFF8E1 100%); }
h1 { font-weight: 800 !important; font-size: 3rem !important;
     background: linear-gradient(90deg, #0B1F4B, #1D4ED8, #C9A227);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
h2, h3 { color: #0B1F4B !important; font-weight: 700 !important; }
.sub { color: #475569; font-weight: 600; margin-top: -0.6rem; }
.card { background: white; border-radius: 18px; padding: 1.1rem 1.4rem; margin: 0.6rem 0;
        box-shadow: 0 6px 24px rgba(11,31,75,0.12); border-left: 6px solid #C9A227; }
.decision { font-size: 2.4rem; font-weight: 800; }
.stButton>button { background: linear-gradient(90deg, #0B1F4B, #1D4ED8); color: white; border: none;
        border-radius: 12px; padding: 0.6rem 1.8rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

model = joblib.load("loanwise_model.joblib")
FEATS = ["LIMIT_BAL", "AGE", "EDUCATION", "MARRIAGE", "PAY_1",
         "delay_months", "avg_bill", "avg_pay", "utilization", "pay_ratio"]

st.title("🏦 LoanWise")
st.markdown('<p class="sub">Loan approval advisor with an EMI planner. Trained on real credit data. '
            'For learning only, not financial advice.</p>', unsafe_allow_html=True)

st.header("1. Applicant profile")
c1, c2 = st.columns(2)
with c1:
    limit = st.slider("Credit limit (NT$)", 10000, 1000000, 140000, 10000)
    age = st.slider("Age", 21, 75, 35)
    edu = st.selectbox("Education", {"Graduate school": 1, "University": 2, "High school": 3, "Other": 4}.keys())
    mar = st.selectbox("Marital status", {"Married": 1, "Single": 2, "Other": 3}.keys())
with c2:
    status_map = {"Paid in full on time": -1, "Paid minimum only": 0, "1 month late": 1,
                  "2 months late": 2, "3 months late": 3, "4+ months late": 4}
    pay1_label = st.selectbox("Latest repayment status", list(status_map.keys()))
    delays = st.slider("Months paid late in the last 6", 0, 6, 0)
    bill = st.slider("Average monthly card bill (NT$)", 0, 500000, 50000, 1000)
    paid = st.slider("Average monthly payment made (NT$)", 0, 500000, 20000, 1000)

edu_v = {"Graduate school": 1, "University": 2, "High school": 3, "Other": 4}[edu]
mar_v = {"Married": 1, "Single": 2, "Other": 3}[mar]
pay1 = status_map[pay1_label]
util = min(bill / limit, 2.0)
ratio = min(paid / (bill + 1), 2.0)

if st.button("Get loan decision"):
    row = pd.DataFrame([[limit, age, edu_v, mar_v, pay1, delays, bill, paid, util, ratio]], columns=FEATS)
    p = model.predict_proba(row)[0][1] * 100

    if p < 40:
        color, word, note = "#16A34A", "APPROVE", "Low default risk. This profile looks safe to lend to."
    elif p < 65:
        color, word, note = "#D97706", "REVIEW", "Moderate risk. A loan officer should look at this manually."
    else:
        color, word, note = "#DC2626", "REJECT", "High default risk based on repayment behaviour."

    st.markdown('<div class="card" style="border-left-color:%s"><div class="decision" style="color:%s">'
                '%s</div><div style="font-size:1.2rem;font-weight:700">Default risk: %.1f%%</div>'
                '<div>%s</div></div>' % (color, color, word, p, note), unsafe_allow_html=True)
    st.progress(int(min(p, 100)))

    st.subheader("How to improve")
    tips = []
    if pay1 > 0:
        tips.append("Clear the overdue payment first. Recent lateness is the strongest warning sign.")
    if delays >= 2:
        tips.append("Pay on time for the next 6 months. Repeated late payments hurt the most.")
    if util > 0.8:
        tips.append("Card usage is above 80%% of the limit. Bring it below 30%%.")
    if ratio < 0.3:
        tips.append("You pay under 30%% of the bill. Paying more than the minimum lowers risk.")
    if not tips:
        tips.append("Great habits. Keep paying on time and keep usage low.")
    for t in tips:
        st.markdown('<div class="card">💡 %s</div>' % t.replace("%%", "%"), unsafe_allow_html=True)

st.header("2. EMI planner")
e1, e2 = st.columns(2)
with e1:
    amount = st.number_input("Loan amount (NT$)", 10000, 5000000, 300000, 10000)
    rate = st.slider("Interest rate (% per year)", 1.0, 25.0, 10.0, 0.5)
with e2:
    years = st.slider("Tenure (years)", 1, 15, 3)
    income = st.number_input("Monthly income (NT$)", 5000, 1000000, 60000, 1000)

n, r = years * 12, rate / 12 / 100
emi = amount / n if r == 0 else amount * r * (1 + r) ** n / ((1 + r) ** n - 1)
share = emi / income * 100
total = emi * n
tone = "#16A34A" if share <= 35 else ("#D97706" if share <= 50 else "#DC2626")
msg = "Comfortable" if share <= 35 else ("Stretching your budget" if share <= 50 else "Too high, reduce the loan or extend the tenure")
st.markdown('<div class="card"><b>Monthly EMI: NT$ %s</b><br>Total repayment: NT$ %s (interest NT$ %s)<br>'
            '<span style="color:%s;font-weight:700">EMI is %.0f%% of income: %s</span></div>'
            % (format(int(emi), ","), format(int(total), ","), format(int(total - amount), ","), tone, share, msg),
            unsafe_allow_html=True)

st.caption("Trained on the real UCI Default of Credit Card Clients dataset. Made for the CodeAlpha ML Internship.")
