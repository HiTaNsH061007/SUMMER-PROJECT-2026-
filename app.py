import streamlit as st
import pandas as pd
import plotly.express as px

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Airline Churn & Segmentation Engine", layout="wide")
st.title("Airline Customer Retention Dashboard")
st.markdown("This dashboard leverages a Random Forest predictive engine and K-Means clustering to identify high-risk flyers and analyze customer behavior.")

# --- 2. DATA LOADING & MERGING ---
@st.cache_data
def load_data():
    seg_df = pd.read_csv('segments.csv')
    model_df = pd.read_csv('model_table.csv')
    
    # Bring in Salary and Loyalty Card from the model table
    df = seg_df.merge(model_df[['Loyalty Number', 'Salary', 'Loyalty Card']], on='Loyalty Number', how='left')
    
    # Fill missing salaries
    df['Salary'] = df['Salary'].fillna(df['Salary'].mean())
    
    # Decode the mathematical labels back into textual Card Tiers
    # LabelEncoder alphabetizes strings: 0=Aurora, 1=Nova, 2=Star
    card_mapping = {0: 'Aurora', 1: 'Nova', 2: 'Star'}
    df['Loyalty Card'] = df['Loyalty Card'].map(card_mapping).fillna('Pending/None')
    
    # Create Risk Level Brackets
    def categorize_risk(risk):
        if risk > 0.70:
            return "High Risk (>70%)"
        elif risk > 0.30:
            return "Moderate Risk (30-70%)"
        else:
            return "Low Risk (<30%)"
            
    df['Risk_Level'] = df['Churn_Risk_Probability'].apply(categorize_risk)
    
    return df

df = load_data()

# --- 3. TOP KPI METRICS ---
st.markdown("### Executive Summary")
col1, col2, col3, col4 = st.columns(4)

total_customers = len(df)
avg_churn = df['Churn_Risk_Probability'].mean() * 100
high_risk_count = len(df[df['Churn_Risk_Probability'] > 0.60])
vip_count = len(df[df['Business_Persona'] == 'Consistent VIPs'])

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Average Churn Risk", f"{avg_churn:.1f}%")
col3.metric("High-Risk Customers (>60%)", f"{high_risk_count:,}")
col4.metric("Total VIPs", f"{vip_count:,}")

st.divider()

# --- 4. OVERALL DISTRIBUTIONS ---
st.markdown("### Customer Base Distributions")

row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.subheader("Customer Segment Distribution")
    persona_counts = df['Business_Persona'].value_counts().reset_index()
    persona_counts.columns = ['Business_Persona', 'Customer_Count']
    
    fig_pie1 = px.pie(
        persona_counts, 
        names='Business_Persona', 
        values='Customer_Count',
        title="Percentage of Total Customer Base",
        hole=0.4 
    )
    st.plotly_chart(fig_pie1, use_container_width=True)

with row1_col2:
    st.subheader("Overall Risk Distribution")
    risk_counts = df['Risk_Level'].value_counts().reset_index()
    risk_counts.columns = ['Risk_Level', 'Customer_Count']
    
    fig_pie2 = px.pie(
        risk_counts, 
        names='Risk_Level', 
        values='Customer_Count',
        title="Percentage of Customer Base by Churn Risk",
        color='Risk_Level',
        color_discrete_map={
            "High Risk (>70%)": "#ef553b",
            "Moderate Risk (30-70%)": "#fdca26",
            "Low Risk (<30%)": "#00cc96"
        },
        hole=0.4
    )
    st.plotly_chart(fig_pie2, use_container_width=True)

st.divider()

# --- 5. LOYALTY CARD BREAKDOWN BY PERSONA ---
st.markdown("### Loyalty Card Demographics per Persona")
st.markdown("This section breaks down the specific loyalty card tiers (Star, Nova, Aurora) held by the customers within each behavioral segment.")

# Identify the core K-Means clusters (ignoring any un-scored 'New Enrollments' if present)
core_personas = [p for p in df['Business_Persona'].unique() if pd.notna(p) and p != 'New Enrollments']

# Dynamically generate 3 side-by-side columns
cols = st.columns(len(core_personas))

for i, persona in enumerate(core_personas):
    with cols[i]:
        # Filter data for this specific persona
        persona_data = df[df['Business_Persona'] == persona]
        card_counts = persona_data['Loyalty Card'].value_counts().reset_index()
        card_counts.columns = ['Loyalty Card', 'Count']
        
        # Build the mini pie chart
        fig_card = px.pie(
            card_counts,
            names='Loyalty Card',
            values='Count',
            title=f"Tier Breakdown: {persona}",
            hole=0.4
        )
        # Put the labels inside the pie chart slices to save space
        fig_card.update_traces(textposition='inside', textinfo='percent+label')
        fig_card.update_layout(showlegend=False) 
        
        st.plotly_chart(fig_card, use_container_width=True)

st.divider()

# --- 6. INDIVIDUAL CUSTOMER SCATTER PLOT ---
st.markdown("### Individual Behavioral Analysis")
st.subheader("Risk vs. Flight Volume")

fig_scatter = px.scatter(
    df, 
    x='Total Flights', 
    y='Churn_Risk_Probability', 
    color='Business_Persona',
    hover_data=['Loyalty Number', 'Loyalty Card', 'Salary'],
    opacity=0.7,
    title="Flight Volume vs. Predicted Churn Risk"
)
fig_scatter.update_layout(xaxis_title="Total Historical Flights", yaxis_title="Churn Risk Probability")
st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

# --- 7. ACTIONABLE BUSINESS TABLE ---
st.markdown("### Urgent Action Required: Top Flight-Risk Customers")
st.markdown("These customers have the highest mathematical probability of abandoning the airline. Provide to Marketing for immediate retention campaigns (e.g., flight discounts or status upgrades).")

danger_zone = df[df['Churn_Risk_Probability'] > 0.70].sort_values(by='Churn_Risk_Probability', ascending=False)

# Include the newly decoded Loyalty Card in the final table for marketing
action_table = danger_zone[['Loyalty Number', 'Business_Persona', 'Loyalty Card', 'Total Flights', 'Salary', 'Churn_Risk_Probability']]

st.dataframe(
    action_table.style.format({
        'Churn_Risk_Probability': '{:.1%}',
        'Salary': '${:,.0f}'
    }), 
    use_container_width=True
)