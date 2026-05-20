import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle
import numpy as np

st.set_page_config(page_title="Uber Ride Intelligence", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv('data/clean_uber_data.csv')

@st.cache_resource
def load_models():
    with open('ml/fare_model.pkl', 'rb') as f:
        fare_model = pickle.load(f)
    with open('ml/demand_model.pkl', 'rb') as f:
        demand_model = pickle.load(f)
    return fare_model, demand_model

df = load_data()
fare_model, demand_model = load_models()

# ── Sidebar Filters ──────────────────────────────────────
st.sidebar.header("Filters")
year_filter = st.sidebar.multiselect("Year", sorted(df['year'].unique()), default=sorted(df['year'].unique()))
hour_range  = st.sidebar.slider("Hour Range", 0, 23, (0, 23))
df_f = df[df['year'].isin(year_filter)]
df_f = df_f[df_f['hour'].between(hour_range[0], hour_range[1])]

# ── Page Tabs ────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Fare Predictor", "Demand Forecast", "Business Insights & Recommendations"])

# ── Tab 1: Overview ──────────────────────────────────────
with tab1:
    st.markdown("""
    <div style='background: linear-gradient(90deg, #FF6B35, #F7931E);
                padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
        <h1 style='color: white; margin:0;'> Uber Ride Intelligence Platform</h1>
        <p style='color: white; opacity:0.85; margin:0;'>
            Operational analytics across 200,000+ trips | New York City 2009–2015
        </p>
    </div>
""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rides",     f"{len(df_f):,}")
    c2.metric("Avg Fare",        f"${df_f['fare_amount'].mean():.2f}")
    c3.metric("Avg Distance",    f"{df_f['distance_km'].mean():.2f} km")
    c4.metric("Avg Passengers",  f"{df_f['passenger_count'].mean():.1f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Rides by Hour")
        hourly = df_f.groupby('hour').size().reset_index(name='rides')
        st.plotly_chart(px.bar(hourly, x='hour', y='rides', color='rides',
                               color_continuous_scale='Blues'), use_container_width=True)
    with col2:
        st.subheader("Fare Distribution")
        st.plotly_chart(px.histogram(df_f, x='fare_amount', nbins=60,
                                     color_discrete_sequence=['#636EFA']), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Rides by Day of Week")
        days_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        daily = df_f.groupby('day').size().reindex(days_order).reset_index(name='rides')
        st.plotly_chart(px.bar(daily, x='day', y='rides', color='rides',
                               color_continuous_scale='Oranges'), use_container_width=True)
    with col4:
        st.subheader("Fare vs Distance")
        sample = df_f.sample(min(2000, len(df_f)))
        st.plotly_chart(px.scatter(sample, x='distance_km', y='fare_amount',
                                   color='passenger_count', opacity=0.5), use_container_width=True)
        
    st.subheader(" Key Business Insights")
    peak_hour = df_f.groupby('hour').size().idxmax()
    peak_day  = df_f.groupby('day').size().idxmax()
    best_fare_hour = df_f.groupby('hour')['fare_amount'].mean().idxmax()

    i1, i2, i3 = st.columns(3)
    i1.info(f" **Peak Demand Hour:** {peak_hour}:00\nHighest ride volume of the day")
    i2.info(f" **Busiest Day:** {peak_day}\nMost rides recorded this day")
    i3.info(f" **Highest Avg Fare Hour:** {best_fare_hour}:00\nBest hour for revenue")

    st.subheader(" Demand Heatmap — Hour vs Day")
    days_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    heatmap_data = df_f.groupby(['day','hour']).size().unstack(fill_value=0)
    heatmap_data = heatmap_data.reindex(days_order)

    fig_heat = px.imshow(
        heatmap_data,
        color_continuous_scale='YlOrRd',
        labels=dict(x="Hour of Day", y="Day", color="Rides"),
        title="Ride Volume by Day and Hour"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# ── Tab 2: Fare Predictor ────────────────────────────────
with tab2:
    st.title(" Predict Your Fare")
    st.markdown("Enter trip details below to get an estimated fare.")

    c1, c2, c3 = st.columns(3)
    distance    = c1.number_input("Distance (km)", 0.5, 50.0, 5.0)
    hour        = c2.slider("Hour of Day", 0, 23, 8)
    passengers  = c3.slider("Passengers", 1, 6, 1)
    day_of_week = st.selectbox("Day", ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
    month       = st.slider("Month", 1, 12, 6)

    day_map = {'Monday':0,'Tuesday':1,'Wednesday':2,'Thursday':3,'Friday':4,'Saturday':5,'Sunday':6}

    if st.button(" Predict Fare"):
        input_data = [[distance, hour, day_map[day_of_week], month, passengers]]
        prediction = fare_model.predict(input_data)[0]
        st.success(f"### Estimated Fare: **${prediction:.2f}**")
        st.info(f"Based on {distance:.1f} km trip at {hour}:00 on a {day_of_week}")

# ── Tab 3: Demand Forecast ───────────────────────────────
with tab3:
    st.title(" Ride Demand Forecast")
    st.markdown("Predict expected ride demand for any hour.")

    c1, c2, c3 = st.columns(3)
    f_month = c1.slider("Month", 1, 12, 6, key='dm')
    f_day   = c2.selectbox("Day", ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'], key='dd')
    f_hour  = c3.slider("Hour", 0, 23, 9, key='dh')

    if st.button(" Forecast Demand"):
        pred_demand = demand_model.predict([[f_month, day_map[f_day], f_hour]])[0]
        st.success(f"### Expected Rides: **{int(pred_demand)}**")

        # Show full day forecast
        hours = list(range(24))
        preds = [demand_model.predict([[f_month, day_map[f_day], h]])[0] for h in hours]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hours, y=preds, mode='lines+markers', fill='tozeroy'))
        fig.update_layout(title=f"Hourly Demand Forecast — {f_day}, Month {f_month}",
                          xaxis_title="Hour", yaxis_title="Predicted Rides")
        st.plotly_chart(fig, use_container_width=True)

# ── Tab 4: Business Insights ────────────────────────────
with tab4:
    st.title("💡 Business Insights & Recommendations")
    st.markdown("Data-driven answers to real operational questions.")

    # ── Insight 1: Surge Pricing ──
    st.subheader("1. Untapped Surge Pricing Opportunities")
    hourly_stats = df_f.groupby('hour').agg(
        ride_count=('fare_amount','count'),
        avg_fare=('fare_amount','mean')
    ).reset_index()
    hourly_stats['demand_index']  = (hourly_stats['ride_count'] - hourly_stats['ride_count'].mean()) / hourly_stats['ride_count'].std()
    hourly_stats['fare_index']    = (hourly_stats['avg_fare']   - hourly_stats['avg_fare'].mean())   / hourly_stats['avg_fare'].std()
    hourly_stats['opportunity']   = hourly_stats['demand_index'] - hourly_stats['fare_index']
    top_hours = hourly_stats.sort_values('opportunity', ascending=False).head(5)

    fig1 = px.bar(top_hours, x='hour', y='opportunity',
                  color='opportunity', color_continuous_scale='Reds',
                  labels={'hour':'Hour of Day','opportunity':'Opportunity Score'},
                  title='Hours with High Demand but Below-Average Fares')
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown("> **Recommendation:** Activating surge pricing during these hours could increase per-trip revenue without reducing demand volume.")
    st.dataframe(
        top_hours[['hour','ride_count','avg_fare','opportunity']]
        .rename(columns={'hour':'Hour','ride_count':'Rides','avg_fare':'Avg Fare ($)','opportunity':'Opportunity Score'})
        .round(2).reset_index(drop=True)
    )

    st.divider()

    # ── Insight 2: Underserved Time Slots ──
    st.subheader("2. Underserved Time Slots — Driver Supply Gap")
    night_hours = df_f[df_f['hour'].between(0, 5)]
    day_hours   = df_f[~df_f['hour'].between(0, 5)]
    n1, n2 = st.columns(2)
    n1.metric("Avg Fare (Night 12am–5am)", f"${night_hours['fare_amount'].mean():.2f}")
    n2.metric("Avg Fare (Day 6am–11pm)",   f"${day_hours['fare_amount'].mean():.2f}")
    st.markdown("> **Recommendation:** Night-time trips command higher fares but likely have fewer drivers. Incentivizing night-shift drivers could capture this high-value demand.")

    st.divider()

    # ── Insight 3: Passenger Count vs Fare Efficiency ──
    st.subheader("3. Passenger Count vs Revenue Efficiency")
    pass_stats = df_f.groupby('passenger_count').agg(
        total_rides=('fare_amount','count'),
        avg_fare=('fare_amount','mean')
    ).reset_index()
    fig2 = px.bar(pass_stats, x='passenger_count', y='avg_fare',
                  color='avg_fare', color_continuous_scale='Greens',
                  labels={'passenger_count':'Passengers','avg_fare':'Avg Fare ($)'},
                  title='Average Fare by Passenger Count')
    st.plotly_chart(fig2, use_container_width=True)
    st.markdown("> **Recommendation:** Solo rides dominate volume but group rides yield higher fares. Promoting shared/group ride incentives could improve per-trip revenue.")

    st.divider()

    # ── Insight 4: YoY Growth ──
    st.subheader("4. Year-over-Year Revenue & Ride Growth")
    yoy = df_f.groupby('year').agg(
        total_rides=('fare_amount','count'),
        total_revenue=('fare_amount','sum')
    ).reset_index()
    fig3 = px.line(yoy, x='year', y=['total_rides','total_revenue'],
                   title='YoY Ride Count and Revenue Trend',
                   markers=True)
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("> **Recommendation:** Identify years with revenue dips despite ride growth — this signals fare compression and a need for dynamic pricing policy revision.")