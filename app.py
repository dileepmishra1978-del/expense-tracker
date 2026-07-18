import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import speech_recognition as sr
from datetime import datetime
from db_ops import init_db, load_expenses, save_expense, delete_expenses, factory_reset

st.set_page_config(page_title="Smart Expense Tracker", page_icon="💸", layout="wide")

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'expense_model.pkl')
CATEGORIES = ['Food', 'Travel', 'Entertainment', 'Utilities', 'Groceries', 'Shopping', 'Health', 'Education', 'Other']

init_db()

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

ml_model = load_model()

# Initialize session state 
if 'predicted_category' not in st.session_state:
    st.session_state.predicted_category = CATEGORIES[0]
if 'description' not in st.session_state:
    st.session_state.description = ""
if 'amount' not in st.session_state:
    st.session_state.amount = 0.0
if 'confidence' not in st.session_state:
    st.session_state.confidence = 0.0
if 'date' not in st.session_state:
    st.session_state.date = datetime.today()
if 'budget' not in st.session_state:
    st.session_state.budget = 5000.0
if 'income' not in st.session_state:
    st.session_state.income = 10000.0

def predict_category():
    desc = st.session_state.description
    if desc and ml_model:
        try:
            pred_probs = ml_model.predict_proba([desc])[0]
            max_index = pred_probs.argmax()
            pred = ml_model.classes_[max_index]
            conf = pred_probs[max_index] * 100
            
            st.session_state.predicted_category = pred
            st.session_state.confidence = conf
        except Exception as e:
            pass
    else:
        st.session_state.confidence = 0.0

def process_audio():
    audio_val = st.session_state.get('audio_input_widget')
    if audio_val is not None:
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(audio_val) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data)
                st.session_state.description = text
                predict_category()
        except sr.UnknownValueError:
            st.session_state.audio_error = "Could not understand the audio."
        except sr.RequestError as e:
            st.session_state.audio_error = f"Speech service error; {e}"
        except Exception:
            st.session_state.audio_error = "Ensure microphone permissions are granted."

def submit_expense():
    desc = st.session_state.description
    amount = st.session_state.amount
    cat = st.session_state.category_input
    d = st.session_state.date
    
    if desc and amount > 0:
        save_expense(d, desc, amount, cat)
        st.session_state.expense_logged = True
        
        st.session_state.description = ""
        st.session_state.amount = 0.0
        st.session_state.confidence = 0.0
    else:
        st.session_state.expense_error = True

def generate_insights(data):
    if data.empty:
        return
    
    total = data['Amount'].sum()
    if total > 0:
        cat_group = data.groupby('Category')['Amount'].sum()
        max_cat = cat_group.idxmax()
        max_val = cat_group.max()
        
        if (max_val / total) > 0.40:
            st.warning(f"⚠️ **Watch Out!** You spent ₹{max_val:,.2f} on **{max_cat}**, which makes up {(max_val/total)*100:.1f}% of your total spending. Consider cutting back.")
            
    # Check granular budget caps
    food_spent = data[data['Category'] == 'Food']['Amount'].sum() if 'Food' in data['Category'].values else 0
    ent_spent = data[data['Category'] == 'Entertainment']['Amount'].sum() if 'Entertainment' in data['Category'].values else 0
    
    food_budget = st.session_state.get('food_budget', 2000.0)
    ent_budget = st.session_state.get('ent_budget', 2000.0)
    
    if food_spent > food_budget:
        st.error(f"🚨 **Food Cap Exceeded!** You went over your Food limit by **₹{(food_spent - food_budget):,.2f}**.")
    if ent_spent > ent_budget:
        st.error(f"🚨 **Entertainment Cap Exceeded!** You went over your Entertainment limit by **₹{(ent_spent - ent_budget):,.2f}**.")
    
    if len(data) > 5:
        st.success("🎯 **Great Tracking!** You've actively logged over 5 transactions! Consistent tracking uncovers hidden saving trends.")

# --- Sidebar ---
st.sidebar.header("Add New Expense")

if st.session_state.get('expense_logged'):
    st.sidebar.success("Expense logged successfully!")
    st.session_state.expense_logged = False
if st.session_state.get('expense_error'):
    st.sidebar.error("Please enter a description and amount greater than 0.")
    st.session_state.expense_error = False

st.sidebar.date_input("Date", key="date")
st.sidebar.text_input("Description", key="description", on_change=predict_category, help="Type description and press enter to auto-categorize")

st.sidebar.audio_input("🎤 Voice-Activated Expense Input", key='audio_input_widget', on_change=process_audio)
if st.session_state.get('audio_error'):
    st.sidebar.error(st.session_state.audio_error)
    st.session_state.audio_error = None

if st.session_state.description:
    conf = st.session_state.confidence
    if conf > 0:
        if conf >= 50:
            st.sidebar.success(f"🤖 AI Confidence: {conf:.1f}%")
        else:
            st.sidebar.warning(f"⚠️ Low AI Confidence: {conf:.1f}% - Please review.")

st.sidebar.number_input("Amount (₹)", min_value=0.0, format="%.2f", key="amount")

try:
    cat_index = CATEGORIES.index(st.session_state.predicted_category)
except ValueError:
    cat_index = 0

st.sidebar.selectbox("Category", options=CATEGORIES, index=cat_index, key="category_input")

st.sidebar.button("Log Expense", on_click=submit_expense)

st.sidebar.divider()
st.sidebar.header("Settings")
st.sidebar.number_input("Monthly Income (₹)", min_value=0.0, step=1000.0, key="income")
st.sidebar.number_input("Set Monthly Budget (₹)", min_value=0.0, step=500.0, key="budget")

with st.sidebar.expander("⚙️ Advanced Category Limits"):
    st.number_input("Food Cap (₹)", value=2000.0, step=100.0, key="food_budget")
    st.number_input("Entertainment Cap (₹)", value=2000.0, step=100.0, key="ent_budget")

with st.sidebar.expander("⚠️ System Administration"):
    if st.button("Reset Database to Factory Baseline"):
        factory_reset()
        st.rerun()

# --- Main Dashboard ---
st.title("💸 Smart Expense Tracker")
st.markdown("Track your expenses with AI-powered auto-categorization.")

df = load_expenses()
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(by='Date')

if not df.empty:
    total_spent = df['Amount'].sum()
    total_txns = len(df)
    budget = st.session_state.budget
    income = st.session_state.income
    
    current_month = datetime.today().month
    current_year = datetime.today().year
    current_month_spent = df[(df['Date'].dt.month == current_month) & (df['Date'].dt.year == current_year)]['Amount'].sum()
    safe_to_spend = income - current_month_spent
    
    cat_group = df.groupby('Category')['Amount'].sum().reset_index()
    top_category = cat_group.loc[cat_group['Amount'].idxmax()]['Category']
    
    # KPI METRICS CARDS
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("💰 Safe-to-Spend", f"₹{safe_to_spend:,.2f}")
    m2.metric("Total Expenses (₹)", f"₹{total_spent:,.2f}")
    m3.metric("Total Transactions", f"{total_txns}")
    m4.metric("Top Category", f"{top_category}")
    
    if income > 0 and safe_to_spend < (0.20 * income):
        st.warning(f"⚠️ **Alert:** Your Safe-to-Spend balance (₹{safe_to_spend:,.2f}) has dropped below 20% of your Monthly Income!")
        
    st.divider()
    
    # FILTER EXPANDER
    with st.expander("🔍 Filter & Export Transactions"):
        filter_cats = st.multiselect("Filter by Category", options=CATEGORIES, default=df['Category'].unique().tolist())
        
        min_date = df['Date'].min().date()
        max_date = df['Date'].max().date()
        
        if min_date == max_date:
            d_start = st.date_input("Start Date", min_date)
            d_end = st.date_input("End Date", max_date)
        else:
            d_range = st.slider("Date Range", min_value=min_date, max_value=max_date, value=(min_date, max_date))
            d_start, d_end = d_range[0], d_range[1]
            
        mask = (df['Category'].isin(filter_cats)) & (df['Date'].dt.date >= d_start) & (df['Date'].dt.date <= d_end)
        filtered_df = df.loc[mask]
        
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=filtered_df.to_csv(index=False).encode('utf-8'),
            file_name='filtered_expenses.csv',
            mime='text/csv'
        )
        
    # LAYOUT GRID: Line Chart & Fixed Charges
    col_chart, col_fixed = st.columns([3, 1])
    
    with col_chart:
        with st.container(border=True):
            st.subheader("📈 Spending dynamic")
            if not filtered_df.empty:
                trend_df = filtered_df.groupby('Date')['Amount'].sum().reset_index()
                trend_df['Cumulative Spending'] = trend_df['Amount'].cumsum()
                
                fig_line = px.line(
                    trend_df, 
                    x='Date', 
                    y='Cumulative Spending', 
                    markers=True,
                    color_discrete_sequence=['#CCFF00']
                )
                fig_line.update_traces(line=dict(width=4))
                fig_line.update_layout(
                    xaxis_title="",
                    yaxis_title="Amount (₹)",
                    xaxis=dict(showgrid=False),
                    yaxis=dict(showgrid=False),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=20, b=20, l=20, r=20)
                )
                st.plotly_chart(fig_line, use_container_width=True)
            else:
                st.info("No data available to plot trends.")
                
    with col_fixed:
        with st.container(border=True):
            st.subheader("📅 Fixed Charges")
            keywords = ['bill', 'netflix', 'wifi', 'subscription', 'monthly']
            recurring_mask = filtered_df['Description'].str.lower().str.contains('|'.join(keywords), na=False)
            recurring_df = filtered_df[recurring_mask]
            
            if not recurring_df.empty:
                total_recurring = recurring_df['Amount'].sum()
                st.metric("Total Overhead", f"₹{total_recurring:,.2f}")
                st.markdown("---")
                colors = ['🟢', '🟡', '🟣', '🔵', '🟠', '🔴']
                for i, row in recurring_df.iterrows():
                    emoji = colors[i % len(colors)]
                    st.markdown(f"**{emoji} {row['Description']}**  \n₹{row['Amount']:,.2f}")
            else:
                st.info("No fixed charges detected.")

    # LAYOUT GRID 2: Pie Chart & Insights
    col_pie, col_insights = st.columns([1, 1])
    with col_pie:
        with st.container(border=True):
            st.subheader("🥧 Spending Breakdown")
            if not filtered_df.empty:
                filtered_cat_group = filtered_df.groupby('Category')['Amount'].sum().reset_index()
                fig = px.pie(
                    filtered_cat_group, 
                    values='Amount', 
                    names='Category', 
                    hole=0.4,
                    color_discrete_sequence=px.colors.sequential.Plotly3
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=20, b=20, l=0, r=0),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No data matches your filters.")
                
    with col_insights:
        with st.container(border=True):
            st.subheader("🤖 Automated Spending Insights")
            generate_insights(filtered_df)
            
            st.markdown("---")
            st.subheader("Monthly Budget Tracker")
            budget_pct = (total_spent / budget) * 100 if budget > 0 else 0
            prog_value = min(budget_pct / 100.0, 1.0)
            if budget_pct < 70:
                st.success(f"Used {budget_pct:.1f}% of ₹{budget:,.2f}. You are in the green! 🟢")
                st.progress(prog_value)
            elif 70 <= budget_pct <= 90:
                st.warning(f"Used {budget_pct:.1f}% of ₹{budget:,.2f}. Watch your spending! 🟡")
                st.progress(prog_value)
            else:
                st.error(f"Used {budget_pct:.1f}% of ₹{budget:,.2f}. Limit exceeded! 🔴")
                st.progress(prog_value)

    # 3. CLEAN HORIZONTAL SUB-METRICS (TRANSACTION LOG)
    with st.container(border=True):
        st.subheader("📋 Transaction Log History")
        display_df = filtered_df.copy()
        display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
        
        st.markdown("**Manage Data:** Check the 'Remove' box next to an expense and confirm below to delete it.")
        display_df.insert(0, "Delete", False)
        
        edited_df = st.data_editor(
            display_df, 
            use_container_width=True, 
            hide_index=True,
            column_config={
                "Delete": st.column_config.CheckboxColumn("Remove", default=False)
            }
        )
        
        to_delete = edited_df[edited_df["Delete"] == True]
        if not to_delete.empty:
            if st.button("🗑️ Confirm Deletion of Selected Rows", type="primary"):
                delete_expenses(list(to_delete.index))
                st.rerun()

    # 4. INTERACTIVE BILL SPLITTER
    with st.container(border=True):
        st.subheader("👥 Split a Logged Bill")
        if not filtered_df.empty:
            bill_options = filtered_df.apply(lambda row: f"{row['Description']} (₹{row['Amount']})", axis=1).tolist()
            
            split_col1, split_col2, split_col3 = st.columns(3)
            with split_col1:
                selected_bill = st.selectbox("Select Transaction to Split", options=bill_options)
            with split_col2:
                num_people = st.number_input("Number of People", min_value=1, value=2, step=1)
            with split_col3:
                if selected_bill:
                    selected_idx = bill_options.index(selected_bill)
                    selected_amount = filtered_df.iloc[selected_idx]['Amount']
                    per_person = selected_amount / num_people
                    st.info(f"Each person owes: **₹{per_person:,.2f}**")
        else:
            st.info("No transactions available to split.")

else:
    st.info("No expenses logged yet. Add your first expense in the sidebar to get started!")
